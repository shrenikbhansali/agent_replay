"""Decompose a feasibility fallback into standalone, unique backup, visible backup.

A primary answer can be unusable (SQL execution or public test failure)
or wrong despite passing that check. A perfect primary implies feasibility.
All measurements here are development diagnostics on existing proposals.
"""

import numpy as np
from tiebench import save_json
from . import REPORT
from .published import SIZES, panel
from .banks import load_panel


def per_item(x, y, valid):
    assert np.all(x <= valid)
    possible = (1 - x) * y
    rescued = (1 - valid) * y
    missed = (valid - x) * y
    used = x + rescued
    assert np.all(used == np.where(valid, x, y))
    assert np.array_equal(possible, rescued + missed)
    return dict(
        solo=x,
        executable=valid,
        available=possible,
        rescued=rescued,
        still_wrong=missed,
        coverage=x + possible,
        system=used,
    )


def summaries(matrix, clusters, boot):
    keys, index = np.unique(clusters, return_inverse=True)
    m = np.stack(list(matrix.values()))
    counts = m @ np.eye(len(keys))[index]
    totals = m.sum(1)
    size = np.bincount(index)
    n = len(clusters)
    sample = 100 * (boot @ counts.T) / (boot @ size)[:, None]
    drop = 100 * (totals[:, None] - counts) / (n - size)
    intervals = np.percentile(sample, [2.5, 97.5], axis=0)
    return {
        name: dict(
            n=int(totals[j]),
            point=100 * totals[j] / n,
            ci95=intervals[:, j].tolist(),
            loco=[drop[j].min(), drop[j].max()],
        )
        for j, name in enumerate(matrix)
    }


def exchange(p, x, z, y, boot):
    old = per_item(p.ok[x], p.ok[y], p.signal[x])
    new = per_item(p.ok[z], p.ok[y], p.signal[z])
    delta = {k: new[k] - old[k] for k in old}
    assert np.array_equal(delta["solo"] + delta["rescued"], delta["system"])
    assert np.array_equal(delta["coverage"] - delta["still_wrong"], delta["system"])
    same = p.ok[x] == p.ok[z]
    extra = dict(
        same=delta["system"] * same,
        changed=delta["system"] * (~same),
        new_only=(p.ok[z] > p.ok[x]).astype(int),
        old_only=(p.ok[x] > p.ok[z]).astype(int),
        upgrades=(delta["system"] > 0).astype(int),
        regressions=(delta["system"] < 0).astype(int),
    )
    assert np.array_equal(extra["same"] + extra["changed"], delta["system"])
    report = summaries({**delta, **extra}, p.cluster, boot)
    series = lambda v: {k: int(a.sum()) for k, a in v.items()}
    return dict(names=[x, z, y], before=series(old), after=series(new), contrast=report)


def screen(key, p, panels):
    rng = np.random.default_rng(140501)
    n = len(set(p.cluster))
    boot = rng.multinomial(n, np.ones(n) / n, size=10000).astype(float)
    stored = {}
    for x, z, y in panels:
        d = exchange(p, x, z, y, boot)
        tag = f"{x}_{z}_{y}"
        stored[tag] = d
        val = d["contrast"]
        print(
            key,
            tag,
            "n",
            len(p.rows),
            "delta",
            {k: round(val[k]["point"], 2) for k in ["solo", "rescued", "coverage", "system", "same"]},
            "ci95",
            np.round(val["system"]["ci95"], 2),
        )
    return dict(sources=p.hashes, n=len(p.rows), groups=n, panels=stored)


def run():
    cases = {}
    for task in SIZES:
        for metric in ("success", "strict", "bag", "sets"):
            key = f"{task}_{metric}"
            p = panel(task, grade_name=metric)
            cases[key] = screen(key, p, [("qwen3", "gemma412", "o37"), ("o37", "gemma412", "qwen3")])
    for task, swaps in [
        ("bird", [("qwen3", "gemma412", "o37"), ("gr8", "ms24", "o37")]),
        ("lcb", [("phi14", "ms24", "o37"), ("gr8", "o332", "o37")]),
    ]:
        key = task + "_screen"
        cases[key] = screen(key, load_panel(task), swaps)
    save_json(REPORT / "recoverability.json", cases, overwrite=True)


if __name__ == "__main__":
    run()
