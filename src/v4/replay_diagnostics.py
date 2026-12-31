"""Conditional fallback on the already evaluated workloads and opportunity for a new test."""

from collections import Counter
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from tiebench import sha256_file, hx
from . import ROOT, replay_result as s, award_bank as grade
from .award_data import read, store, load
from .math_data import boxed, numeric

p, st = s.p, s.st
ARMS = ("base", *st.ARMS)


@lru_cache(maxsize=12)
def weights(n, k, nnew=None, knew=None):
    rng = np.random.default_rng(261720)
    w = rng.multinomial(nnew or n, np.full(n, 1 / n), size=10000) / (nnew or n)
    b = rng.multinomial(knew or k, np.full(k, 1 / k), size=10000) / (knew or k)
    return w, b


def draws(x, nnew=None, knew=None):
    k, n = x.shape
    w, b = weights(n, k, nnew, knew)
    return ((w @ x.T) * b).sum(1)


def estimate(x):
    return dict(
        pp=float(x.mean() * 100),
        seeds=(x.mean(1) * 100).tolist(),
        ci95=(np.quantile(draws(x), [0.025, 0.975]) * 100).tolist(),
    )


def power(x):
    scenarios = {}
    for n in (384, 802, 1200):
        for k in (3, 6):
            noise = 100 * (draws(x, n, k) - x.mean())
            scenarios[f"n{n}_k{k}"] = {
                str(scale): float(
                    (5 + scale * (noise + np.quantile(noise, 0.05)) > 0).mean()
                )
                for scale in (1, 1.5)
            }
    return scenarios


def wrong(values, cap, gold):
    vs = [numeric(boxed(x)) for x in values]
    return {
        a: i
        for i, a in enumerate(vs)
        if not cap[i] and a is not None and a != gold and vs.count(a) == 1
    }


def availability():
    keys = load("math", True)
    groups = [
        r
        for j in range(8)
        for r in grade.collection.groups("math", j)
        if r["part"] == "screen"
    ]
    result = {}
    for bank in (0, 1):
        rows = [r for r in groups if r["bank"] == bank]
        assert len(rows) == len({r["id"] for r in rows}) == 802
        ext = elig = 0
        count = Counter()
        for r in rows:
            valid = wrong(
                [v["text"] for v in r["options"]],
                [v["stop"] is None for v in r["options"]],
                keys[r["id"]],
            )
            m = sum(j in (0, 3) for j in valid.values())
            ext += m
            elig += len(valid)
            count["anywhere"] += int(bool(valid))
            count["endpoints_" + str(m)] += 1
        result[str(bank)] = dict(
            n=len(rows),
            counts=count,
            endpoint_slots=ext,
            total_slots=elig,
            absolute_max=ext / (2 * len(rows)),
            uniform_max=elig / (4 * len(rows)),
        )
    return result


def fetch(d, k, a, seed, report, rows):
    root = st.location(d, k, a, seed)
    g = read(root / "grades.json")
    assert g["info"] == report["models"][k]["receipts"][f"{a}-{seed}"]
    assert g["script"] == sha256_file(s.__file__) and hx(g["metrics"]) == g["digest"]
    assert g["config"] == dict(
        key=k,
        arm=a,
        seed=seed,
        code=st.tr.identity(),
        data=st.source(d),
        cap=512,
        base=a == "base",
    )
    meta, raw = st.tr.verify(root, g["config"])
    assert meta["answers"] == g["info"]["answers"]
    assert [x["id"] for x in raw] == list(range(p.N * 4))
    metrics = np.asarray(g["metrics"], float).reshape(p.N, 4, 4)
    z = np.zeros((p.N, 2, 2))
    keys = load("math", True) if d == "math" else {}
    echo = Counter()
    for i, r in enumerate(rows):
        text = raw[i * 4 + 3]["raw"]
        if raw[i * 4 + 3]["ended"]:
            echo["question"] += int(text == r["stem"])
            echo["message"] += int(text == st.m.content(r, solo=True))
        if d != "math":
            continue
        orders = p.displays(dict(candidates=list(range(6)), id=r["id"]))
        for b, ix in enumerate(orders[1:]):
            valid = wrong(
                [r["candidates"][j] for j in ix],
                [r["caps"][j] for j in ix],
                keys[r["id"]],
            )
            x = raw[i * 4 + 1 + b]
            label = numeric(boxed(x["raw"]))
            if x["ended"] and label in valid:
                direction = 1 if valid[label] < 2 else -1
                assert not metrics[i, 1 + b, 0]
                z[i, b] = [
                    direction,
                    direction
                    * int(x["raw"].strip() == r["candidates"][ix[valid[label]]]),
                ]
    return metrics, z.mean(1), dict(echo)


def study(d):
    rows = p.verify(d)
    file = st.HOME / f"report-{d}.json"
    report = read(file)
    assert report["forecast"] == st.released(d) and report["script"] == sha256_file(
        s.__file__
    )
    caps = np.array([[r["caps"][j] for j in [0, 1, 2, 3, 4, 5]] for r in rows], bool)
    good = np.array([r["grades"] for r in rows], int)
    result = {}
    for k in st.KEYS:
        scores, sign, echo = {}, {}, {}
        for a in ARMS:
            runs = [
                fetch(d, k, a, seed, report, rows)
                for seed in ((0,) if a == "base" else p.SEEDS)
            ]
            scores[a] = np.stack([r[0] for r in runs])
            sign[a] = np.stack([r[1] for r in runs])
            echo[a] = [r[2] for r in runs]
        obj = dict(solo_exact=echo)
        for name, ix, sl in [
            ("original", [0, 1, 2, 3], slice(0, 1)),
            ("upgraded", [0, 1, 4, 5], slice(1, 3)),
        ]:
            n = good[:, ix].sum(1)
            all_done = ~caps[:, ix].any(1)
            obj[name] = {}
            for tag, mask in (
                ("none", n == 0),
                ("one", n == 1),
                ("several", n > 1),
                ("none_uncapped", (n == 0) & all_done),
            ):
                sample = dict(n=int(mask.sum()))
                obj[name][tag] = sample
                if not mask.any():
                    continue
                arms = {}
                for a, x in scores.items():
                    ok, cp, novel, cap = x[:, mask, sl, :].transpose(3, 0, 1, 2)
                    assert (ok * (1 - cp) == novel).all()
                    arms[a] = ok.mean(2)
                    sample[a] = dict(
                        accuracy=estimate(arms[a]),
                        unaided_pp=float(x[:, mask, 3, 0].mean() * 100),
                        wrong_copy_pp=float(((1 - ok) * cp).mean() * 100),
                        cap_pp=float(cap.mean() * 100),
                        correct_copy_pp=float((ok * cp).mean() * 100),
                    )
                sample["delta"] = {
                    f"{x}_minus_{y}": estimate(arms[x] - arms[y])
                    for x, y in (
                        ("aligned", "base"),
                        ("crossed", "base"),
                        ("aligned", "crossed"),
                    )
                }
        if d == "math":
            delta = sign["aligned"] - sign["crossed"]
            obj["pair_error"] = {
                a: dict(all=estimate(x[:, :, 0]), exact=estimate(x[:, :, 1]))
                for a, x in {**sign, "contrast": delta}.items()
            }
            obj["sensitivity"] = power(delta[:, :, 0])
        result[k] = obj
    return dict(data=result, report=sha256_file(file))


def main():
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    os.umask(0o077)
    assert wrong(
        [r"\boxed{2}", r"\boxed{2.0}", r"\boxed{1}", r"\boxed{3}"], [0, 1, 0, 0], "1"
    ) == {"3": 3}
    result = dict(
        geometry=availability(),
        models={d: study(d) for d in p.DOMAINS},
        job=os.environ["SLURM_JOB_ID"],
        source=sha256_file(Path(__file__)),
        plans=[
            sha256_file(ROOT / "prereg" / f)
            for f in ("v4_credit_opportunity.md", "v4_absence_diagnostics.md")
        ],
    )
    store(p.HOME / "diagnostic.json", result)
    print(result["geometry"])


if __name__ == "__main__":
    main()
