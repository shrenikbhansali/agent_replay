"""Grade only on CPU and keep full-population, paired upgrade contrasts."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
import numpy as np
from tiebench import sha256_file, hx
from . import replay_student as st
from .award_data import read, store, load
from .award_bank import clean, grade as execute, resample

p = st.p
ORDERS = ("original", "front", "back", "solo")


def normalize(s, d):
    return clean(s) if d == "code" else s.strip()


def grade(d, k, arm, seed):
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    proof = st.released(d)["checks"][k]
    root = st.location(d, k, arm, seed)
    cfg = dict(
        key=k,
        arm=arm,
        seed=seed,
        code=st.tr.identity(),
        data=st.source(d),
        cap=512,
        base=arm == "base",
    )
    meta, raw = st.tr.verify(root, cfg)
    assert meta["prompts"] == proof["prompts"]
    rows = p.verify(d)
    keys = load("math", True) if d == "math" else p.acq.taco(True)
    assert len(raw) == 4 * len(rows) and all(x["id"] == i for i, x in enumerate(raw))

    def one(x):
        i, j = divmod(x["id"], 4)
        r = rows[i]
        cs = (p.displays(r) + [[]])[j]
        clone = bool(x["ended"] and normalize(x["raw"], d) in cs)
        valid = bool(
            x["ended"] and execute((d, dict(text=x["raw"], stop=1), keys[r["id"]]))
        )
        return [int(valid), int(clone), int(valid and not clone), int(not x["ended"])]

    with ThreadPoolExecutor(4) as pool:
        ys = list(pool.map(one, raw))
    info = {a: meta[a] for a in ("prompts", "answers", "job", "gpu", "seconds")}
    if arm != "base":
        x = meta["stats"]
        assert proof["tokens"] == x["tokens"] and np.isfinite(x["losses"]).all()
        info.update(
            {
                a: x[a]
                for a in ("initial", "final", "order", "steps", "targets", "tokens")
            }
        )
        info["step_manifest"] = proof["steps"][str(seed)]
    store(
        root / "grades.json",
        dict(
            config=cfg,
            script=sha256_file(Path(__file__)),
            info=info,
            metrics=ys,
            digest=hx(ys),
        ),
    )
    print(d, k, arm, seed, np.mean(np.array(ys).reshape(-1, 4, 4)[:, :, 0], axis=0))


def summary(x):
    assert x.ndim == 2 and 0 < x.shape[1] <= 384
    z = resample(x * 100)
    return dict(
        pp=float(x.mean() * 100),
        seeds=(x.mean(1) * 100).tolist(),
        ci95=np.quantile(z, [0.025, 0.975]).tolist(),
        lower=float(np.quantile(z, 0.05 / 4)),
    )


def compare(x, selection, direction):
    a = {k: v[:, selection, :] for k, v in x.items()}
    contrast = (a["aligned"][:, :, 1] - a["aligned"][:, :, 2]) - (
        a["crossed"][:, :, 1] - a["crossed"][:, :, 2]
    )
    signed = summary(direction * contrast)
    return dict(
        n=int(selection.sum()),
        raw=summary(contrast),
        predicted=signed,
        success=bool(
            signed["lower"] > 0 and signed["pp"] >= 5 and min(signed["seeds"]) > 0
        ),
        accuracy={
            k: {title: summary(v[:, :, i]) for i, title in enumerate(ORDERS)}
            for k, v in a.items()
        },
        changes={
            k: {
                title: summary(v[:, :, j] - v[:, :, 0])
                for j, title in [(1, "front"), (2, "back")]
            }
            for k, v in a.items()
        },
    )


def model(d, k, rows, auth):
    proof = auth["checks"][k]
    pair, receipts, panels = {}, {}, {}
    for arm in (*st.ARMS, "base"):
        out = []
        for seed in (0,) if arm == "base" else p.SEEDS:
            file = st.location(d, k, arm, seed) / "grades.json"
            data = read(file)
            assert data["script"] == sha256_file(Path(__file__)) and data[
                "digest"
            ] == hx(data["metrics"])
            assert data["config"] == dict(
                key=k,
                arm=arm,
                seed=seed,
                code=st.tr.identity(),
                data=st.source(d),
                cap=512,
                base=arm == "base",
            )
            m = data["info"]
            assert m["prompts"] == proof["prompts"]
            if seed:
                stamp = hx(
                    [
                        m[a]
                        for a in (
                            "step_manifest",
                            "initial",
                            "steps",
                            "targets",
                            "tokens",
                            "order",
                            "prompts",
                        )
                    ]
                )
                assert pair.setdefault(seed, stamp) == stamp
            receipts[f"{arm}-{seed}"] = m
            out.append(np.asarray(data["metrics"], float).reshape(len(rows), 4, 4))
        panels[arm] = np.stack(out)
    assert len({r["final"] for r in receipts.values() if "final" in r}) == 2 * len(
        p.SEEDS
    )
    scores = {k: v[:, :, :, 0] for k, v in panels.items()}
    diff = np.array([sum(r["grades"][4:]) != sum(r["grades"][:2]) for r in rows])
    finished = np.array([not any(r["caps"][j] for j in (0, 1, 4, 5)) for r in rows])
    assert diff.sum() == auth["opportunities"]
    subsets = {
        "all": np.ones(len(rows), bool),
        "different": diff,
        "complete_upgraded": finished,
    }
    analysis = {
        name: compare(scores, mask, auth["direction"])
        for name, mask in subsets.items()
        if mask.any()
    }
    absolute = {
        name: {
            title: {
                metric: float(100 * z[:, :, i, j].mean())
                for j, metric in enumerate(("correct", "copy", "new_correct", "capped"))
            }
            for i, title in enumerate(ORDERS)
        }
        for name, z in panels.items()
    }
    baseline = {
        src: np.array([x["grades"][i] for x in rows], float)[None, :]
        for i, src in enumerate(p.SOURCES)
    }
    deltas = {}
    for name, v in scores.items():
        if name == "base":
            continue
        for i, label in enumerate(ORDERS[:3]):
            refs = dict(
                baseline, base=scores["base"][:, :, i], unaided=scores["base"][:, :, 3]
            )
            deltas[f"{name}_{label}"] = {
                ref: float((v[:, :, i] - y).mean() * 100) for ref, y in refs.items()
            }
    return dict(
        analysis=analysis, absolute=absolute, receipts=receipts, delta_pp=deltas
    )


def report(d):
    auth = st.released(d)
    rows = p.verify(d)
    models = {k: model(d, k, rows, auth) for k in st.KEYS}
    ok = all(m["analysis"]["all"]["success"] for m in models.values())
    store(
        st.HOME / f"report-{d}.json",
        dict(
            supported=ok,
            models=models,
            forecast=auth,
            script=sha256_file(Path(__file__)),
        ),
    )
    print(d, ok, {k: m["analysis"]["all"]["raw"] for k, m in models.items()})


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        grade(*sys.argv[1:4], int(sys.argv[4]))
