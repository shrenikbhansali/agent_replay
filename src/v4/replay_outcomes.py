"""Check the additive decomposition of student accuracy on the entire workload."""

from functools import lru_cache
import os
from pathlib import Path
import sys
import numpy as np
from tiebench import sha256_file, hx
from . import ROOT, replay_baselines as cheap, replay_result as scores
from .award_data import read, store

LOCK = ROOT / "prereg/v4_teacher_outcomes.md"
st, p = scores.st, scores.p
VIEWS = scores.ORDERS[:3]


def selectors(d, rows):
    orders = [p.displays(dict(id=r["id"], candidates=list(range(6)))) for r in rows]
    available = np.array(
        [
            [any(r["grades"][j] for j in o) for o in a]
            for r, a in zip(rows, orders, strict=True)
        ],
        int,
    )
    assert (available[:, 1] == available[:, 2]).all()
    if d == "math":
        report = read(p.HOME / "cheap-math.json")
        assert report["source"]["script"] == sha256_file(cheap.__file__)
        pred = np.array(
            [
                [
                    r["grades"][
                        cheap.select(d, r["id"], r["candidates"], r["caps"], o)[
                            "plurality"
                        ]
                    ]
                    for o in a
                ]
                for r, a in zip(rows, orders, strict=True)
            ],
            int,
        )
        assert pred.sum(0).tolist() == [
            report["dev"]["counts"][k]["plurality"] for k in VIEWS
        ]
        return available, dict(plurality=pred)
    report = read(p.HOME / "public/summary.json")
    path = p.HOME / "public/selections.json"
    assert sha256_file(path) == report["choices"]
    choices = read(path)["choices"]
    refs = {}
    for rule in ("display", "source"):
        pred = np.array(
            [
                [r["grades"][v[key][rule][1]] for key in VIEWS]
                for r, v in zip(rows, choices, strict=True)
            ],
            int,
        )
        assert pred.sum(0).tolist() == [
            report["summary"]["choices"][k][rule]["with_tests"] for k in VIEWS
        ]
        refs[rule] = pred
    return available, refs


@lru_cache(maxsize=3)
def weights(k):
    rng = np.random.default_rng(258100)
    m = p.N
    w = rng.multinomial(m, np.full(m, 1 / m), size=10000) / m
    s = rng.multinomial(k, np.full(k, 1 / k), size=10000) / k
    return w, s


def summaries(data):
    keys = list(data)
    # All paired outcomes use the same question and seed resampling.
    x = np.stack([data[name] for name in keys], axis=-1)
    k, n, h = x.shape
    assert n == p.N and k in (1, 3)
    w, s = weights(k)
    draws = (w @ x.transpose(1, 0, 2).reshape(n, k * h)).reshape(-1, k, h)
    intervals = np.quantile(
        100 * (s[:, :, None] * draws).sum(1), [0.025, 0.975], axis=0
    )
    return {
        key: dict(
            pp=float(x[:, :, j].mean() * 100),
            seeds=(x[:, :, j].mean(1) * 100).tolist(),
            ci95=intervals[:, j].tolist(),
        )
        for j, key in enumerate(keys)
    }


def attribution(x, ref, available):
    assert np.all(ref <= available)
    ok, copy, novel, cap = x.transpose(3, 0, 1, 2)
    assert np.array_equal(ok * (1 - copy), novel)
    assert not np.any(cap * (ok + copy))
    recovery = ok * (1 - available)
    gain = ok * available * (1 - ref)
    loss = (1 - ok) * ref
    assert np.array_equal(ok - ref, recovery + gain - loss)
    assert np.array_equal(loss, loss * cap + loss * copy + loss * (1 - cap - copy))
    b = np.broadcast_to(ref, ok.shape)
    return dict(
        reader=ok,
        baseline=b,
        net=ok - b,
        recovery=recovery,
        recovery_copy=recovery * copy,
        recovery_changed=recovery * (1 - copy),
        gain_available=gain,
        loss=loss,
        loss_cap=loss * cap,
        loss_copy=loss * copy,
        loss_else=loss * (1 - cap - copy),
    )


def interaction(panels, available, sign):
    def contrast(v):
        return sign * (v[:, :, 1] - v[:, :, 2])

    a, b = panels["aligned"], panels["crossed"]
    total = contrast(a[:, :, :, 0] - b[:, :, :, 0])
    copied = contrast(a[:, :, :, 0] * a[:, :, :, 1] - b[:, :, :, 0] * b[:, :, :, 1])
    other = contrast(a[:, :, :, 2] - b[:, :, :, 2])
    assert np.array_equal(total, copied + other)
    with_pass = total * available[:, 1]
    none = total * (1 - available[:, 1])
    assert np.array_equal(total, with_pass + none)
    return dict(
        signed=total,
        correct_copy=copied,
        other_correct=other,
        with_pass=with_pass,
        no_pass=none,
    )


def checks():
    from itertools import product

    # Every legal combination of cap, success and exact copying, including a
    # terminated match to a previously truncated proposal.
    a = np.array(
        [[ok, copy, ok * (1 - copy), 0] for ok, copy in product(range(2), repeat=2)]
        + [[0, 0, 0, 1]]
    )
    for baseline, can in [(0, 0), (0, 1), (1, 1)]:
        out = attribution(
            a.reshape(1, 5, 1, 4), np.array([[baseline]]), np.array([[can]])
        )
        assert np.all(
            out["net"] == out["recovery"] + out["gain_available"] - out["loss"]
        )
    rng = np.random.default_rng(10)
    panels = {name: a[rng.integers(5, size=(3, p.N, 3))] for name in st.ARMS}
    available = np.tile([0, 1, 1], (p.N, 1))
    available[::2, 1:] = 0
    q = interaction(panels, available, -1)
    for name, m in summaries(q).items():
        test = scores.summary(q[name])
        assert np.allclose(m["ci95"], test["ci95"]) and np.isclose(m["pp"], test["pp"])


def model(d, k, report, available, refs):
    arrays = {}
    for arm in (*st.ARMS, "base"):
        data = []
        for seed in (0,) if arm == "base" else p.SEEDS:
            h = read(st.location(d, k, arm, seed) / "grades.json")
            assert h["info"] == report["receipts"][f"{arm}-{seed}"]
            assert hx(h["metrics"]) == h["digest"] and h["script"] == sha256_file(
                scores.__file__
            )
            data.append(np.array(h["metrics"], int).reshape(p.N, 4, 4)[:, :3, :])
        arrays[arm] = np.stack(data)
        for i, name in enumerate(VIEWS):
            assert np.isclose(
                arrays[arm][:, :, i, 0].mean() * 100,
                report["absolute"][arm][name]["correct"],
            )
    parts = summaries(interaction(arrays, available, st.released(d)["direction"]))
    expected = report["analysis"]["all"]["predicted"]
    for name in ("pp", "seeds", "ci95"):
        assert np.allclose(parts["signed"][name], expected[name])
    results = {}
    for ref, y in refs.items():
        results[ref] = {}
        for arm, x in arrays.items():
            terms = attribution(x, y, available)
            values = {
                v: summaries({a: t[:, :, i] for a, t in terms.items()})
                for i, v in enumerate(VIEWS)
            }
            values["upgraded_mean"] = summaries(
                {a: t[:, :, 1:].mean(-1) for a, t in terms.items()}
            )
            results[ref][arm] = values
    return dict(interaction=parts, comparisons=results)


def main(domain):
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    os.umask(0o077)
    checks()
    rows = p.verify(domain)
    availability, refs = selectors(domain, rows)
    file = st.HOME / f"report-{domain}.json"
    source = dict(
        analysis=sha256_file(Path(__file__)),
        lock=sha256_file(LOCK),
        panel=sha256_file(p.HOME / f"panel-{domain}.json"),
        baseline=sha256_file(
            p.HOME / ("public/summary.json" if domain == "code" else "cheap-math.json")
        ),
    )
    if len(sys.argv) > 2 and sys.argv[2] == "check":
        store(
            st.HOME / f"check-components-{domain}.json",
            dict(source=source, checks=True, job=os.environ["SLURM_JOB_ID"]),
        )
        return
    assert read(st.HOME / f"check-components-{domain}.json")["source"] == source
    data = read(file)
    assert data["script"] == sha256_file(scores.__file__) and data[
        "forecast"
    ] == st.released(domain)
    result = {
        k: model(domain, k, data["models"][k], availability, refs) for k in st.KEYS
    }
    store(
        st.HOME / f"components-{domain}.json",
        dict(
            source=source,
            primary=sha256_file(file),
            models=result,
            job=os.environ["SLURM_JOB_ID"],
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
