"""Paired Monte Carlo errors and score-blind comparator for the new panels.

This second pass does not search for assignments. It replays the original random
draws and evaluates the explicitly specified uniform law on the released slots.
"""

import argparse
from itertools import combinations
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT
from .style_data import PPE, ppe
from . import report_committee as rc
import variance as v

ROOT = REPORT / "matching"


def summary(y):
    vals = np.asarray(y)
    assert len(vals) == v.REDRAW and np.isfinite(vals).all()
    return dict(
        mean=float(vals.mean()), mcse=float(vals.std(ddof=1) / len(vals) ** 0.5)
    )


def redraw():
    ref = load_json(ROOT / "variance.json")
    assert ref["seed"] == v.SEED and ref["draws"] == v.REDRAW
    assert sha256_file(v.__file__) in ref["inputs"]
    rng = np.random.Generator(np.random.PCG64(v.SEED))
    sim = {}
    for task in ppe.TASKS:
        x, _ = ppe.load(PPE, task)
        sim[task] = v.redraw(x["y"], x["scores"][:, :, :13], rng)
    sim["macro"] = sum(sim.values()) / len(sim)
    out = {}
    for t, z in sim.items():
        old = ref["results"][t]
        prices = {
            k: np.array(old["scores"][s][:13])
            for k, s in [("loss_pp", "all_slots"), ("utility_loss", "utility")]
        }
        rows = {}
        for approach, a in zip(v.METHODS, z, strict=True):
            winners = np.abs(a - a.max(1)[:, None]) < 5e-12
            weights = winners / winners.sum(1)[:, None]
            rows[approach] = {}
            for k, score in prices.items():
                y = score.max() - weights @ score
                rec = old["subsets"]["original"]["redrawn"][approach][k]
                diff = max(abs(summary(y)[m] - rec[m]) for m in ("mean", "mcse"))
                assert diff < 1e-10, (t, approach, k, diff)
                rows[approach][k] = y
        out[t] = {
            f"{j}_minus_{i}": {k: summary(rows[j][k] - rows[i][k]) for k in prices}
            for i, j in combinations(v.METHODS, 2)
        }
    return dict(
        evidence=sha256_file(ROOT / "variance.json"),
        seed=v.SEED,
        trials=v.REDRAW,
        estimates=out,
    )


def uniform():
    panels = {}
    for task in rc.TASKS:
        x = rc.proposed(task)
        ref = load_json(rc.OUT / (task + ".json"))
        assert x["keys"] == ref["grids"]
        tables = {}
        for label, (rows, names, den) in x["panels"].items():
            s = ref["panels"][label]
            assert list(names) == s["models"] and den == s["den"]
            assert np.array_equal(
                sum(p[i] for p, i, _ in rows), s["counts"]["released"]
            )
            mat = np.array([p.mean(0) for p, _, _ in rows])
            mean = mat.sum(0) * 100 / den
            cov = (
                sum(
                    np.atleast_2d((a - b).T @ (a - b)) / len(a)
                    for (a, _, _), b in zip(rows, mat, strict=True)
                )
                * (100 / den) ** 2
            )
            assert np.isfinite(mean).all() and np.isfinite(cov).all()
            pairs = []
            for i, j in combinations(range(len(names)), 2):
                sd = max(cov[i, i] + cov[j, j] - 2 * cov[i, j], 0) ** 0.5
                direct = sum((p[:, i] - p[:, j]).var() for p, _, _ in rows)
                assert abs(sd**2 - direct * (100 / den) ** 2) < 1e-10
                pairs.append(
                    dict(
                        left=names[i],
                        right=names[j],
                        gap=float(mean[i] - mean[j]),
                        sd=float(sd),
                    )
                )
            tables[label] = dict(
                models=list(names),
                mean=mean.tolist(),
                sd=np.diag(cov) ** 0.5,
                pairs=pairs,
            )
            tables[label]["sd"] = tables[label]["sd"].tolist()
        panels[task] = dict(
            evidence=sha256_file(rc.OUT / (task + ".json")), tables=tables
        )
    return panels


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=["redraw", "uniform"])
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    output = ROOT / ("checks_" + args.name + ".json")
    ret = dict(
        implementation=sha256_file(__file__),
        result={"redraw": redraw, "uniform": uniform}[args.name](),
    )
    if args.check or output.is_file():
        assert load_json(output) == ret
    else:
        print(save_json(output, ret))
