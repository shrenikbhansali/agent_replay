"""After recording the target-blind choices, bound what a score-aware audit could do."""

import argparse
import numpy as np

from tiebench import load_json, save_json, sha256_file, hx
from . import report_committee as trial
from . import committee_lock as lock

c = lock.c


def ceilings(task, tables, direction):
    rows, _ = lock.rows(task)
    for z, (ref, index, edits), (joint, k, changes) in zip(
        rows, tables["base"], tables["targets"], strict=True
    ):
        assert index == k == z["original"]
        assert np.array_equal(ref, z["ref"]) and np.array_equal(edits, changes)
        # Reuse the committee feasibility machinery, with the signed target
        # gap in a temporary objective column. All other columns stay fixed.
        z["disagreement"] = direction * (joint[:, 0] - joint[:, 1])
    return rows


def endpoint(task, tables, direction, check):
    rows = ceilings(task, tables, direction)
    groups = c.priority(rows, task, "disagreement")
    path = lock.PRIVATE / "headroom" / f"{task}_{direction}.json"
    if not check and not path.exists():
        pick, meta = c.solve(rows, "disagreement", groups, limits=(150, 800))
        save_json(path, dict(choices=pick, solver=meta), privacy_check=False)
    data = load_json(path)
    pick, meta = data["choices"], data["solver"]
    achieved = sum(int(z["disagreement"][i]) for z, i in zip(rows, pick, strict=True))
    # Recheck the dual bound with Python integers, including every option
    # removed during MILP compression. The feasible witnesses do not rely on
    # any solver status, and the bound holds for any signed multiplier vector.
    dual = meta["weights"]
    scale = c.SCALE
    upper = 0
    unconstrained = 0
    original = 0
    ref0 = 0
    ref1 = 0
    targets = 0
    for z, j, (p, o, e), (g, other, changes) in zip(
        rows, pick, tables["base"], tables["targets"], strict=True
    ):
        assert 0 <= j < len(p) and o == other
        ref0 += p[o]
        ref1 += p[j]
        targets += g[j]
        raw = [direction * (int(a) - int(b)) for a, b in g[:, :2]]
        original += raw[o]
        unconstrained += max(raw)
        upper += max(
            scale * v + sum(w * int(x) for w, x in zip(dual, ref - p[o], strict=True))
            for v, ref in zip(raw, p, strict=True)
        )
    assert np.array_equal(ref0, ref1)
    bound = min(unconstrained, upper // scale)
    assert bound == meta["upper"] == achieved + meta["shortfall"] >= achieved
    assert direction * (targets[0] - targets[1]) == achieved
    return dict(
        free=unconstrained * direction,
        released=original * direction,
        feasible=achieved * direction,
        bound=bound * direction,
        closed=achieved == bound,
        scale=scale,
        solver=meta,
        hash=hx(pick),
        aggregate=targets.tolist(),
        references=ref1.tolist(),
        digest=sha256_file(path),
    )


def run(task, check):
    record = trial.OUT / f"{task}.json"
    fixed = load_json(record)
    assert fixed["reporter"] == sha256_file(trial.__file__)
    tables = trial.proposed(task)
    assert fixed["grids"] == tables["keys"] and fixed["panels"] == trial.original_check(
        task, tables
    )
    ends = {
        k: endpoint(task, tables, z, check)
        for k, z in [("minimum", -1), ("maximum", 1)]
    }
    for v in ends.values():
        assert v["released"] == fixed["signed"]["released"][0]
    lo, hi = ends["minimum"], ends["maximum"]
    assert (
        lo["free"]
        <= lo["bound"]
        <= lo["feasible"]
        <= hi["feasible"]
        <= hi["bound"]
        <= hi["free"]
    )
    for rule, values in fixed["signed"].items():
        assert lo["free"] <= values[0] <= hi["free"]
        if rule.startswith("calibrated"):
            assert lo["bound"] <= values[0] <= hi["bound"]
    out = dict(
        task=task,
        score=sha256_file(record),
        den=fixed["den"],
        oracle=ends,
        implementation=sha256_file(__file__),
    )
    card = trial.OUT / f"{task}_range.json"
    if not check and not card.exists():
        save_json(card, out)
    assert load_json(card) == out
    print(
        task,
        [
            [z[k] for k in ("free", "bound", "feasible", "released")]
            for z in ends.values()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=trial.TASKS)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
