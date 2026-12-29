"""How much does the reward-model choice matter on disjoint PPE prompts?

Retrospective analysis of a public benchmark. Recompute with --raw using the
local PPE cache. The default verifies all summaries using anonymous fold counts.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "demo/matching"))
import match  # noqa: E402
import ppe  # noqa: E402

DATA = ROOT / ".bench/oral/ppe"
TASKS = ["gpqa", "ifeval", "math", "mbpp_plus", "mmlu_pro"]
SEED = 20261229
FOLDS, REPEATS, DRAWS = 5, 20, 1024
REF = json.loads((ROOT / "results/v4/matching/curves/summary.json").read_text())


def leader(x):
    # Deterministic model name order for exact ties, allowing floating-point roundoff.
    return (x >= x.max(axis=-1, keepdims=True) - 1e-10).argmax(axis=-1)


def different(top_i, top_j, y):
    """Probability of different grades given a common uniform order of responses."""

    def exclusive(left, right):
        only = left & ~right
        hit = (right & y).sum(1) / right.sum(1)
        return (only & y).sum(1) * (1 - hit) + (only & ~y).sum(1) * hit

    return (exclusive(top_i, top_j) + exclusive(top_j, top_i)) / (top_i | top_j).sum(1)


def check_grades():
    from itertools import permutations, product

    # All nonempty tied top sets and all patterns of binary grades for four slots.
    choices = list(product([False, True], repeat=4))
    x, z, y = map(np.array, zip(*product(choices[1:], choices[1:], choices)))
    outcome = []
    for order in permutations(range(4)):
        a, b = [np.array(order)[m[:, order].argmax(1)] for m in (x, z)]
        row = np.arange(len(x))
        outcome.append(y[row, a] != y[row, b])
    np.testing.assert_allclose(different(x, z, y), np.mean(outcome, axis=0))


def folds(task):
    data, meta = ppe.load(DATA, task)
    scores = data["scores"][:, :, :13]
    y, groups = data["y"], data["groups"]
    assert meta["models"][:13] == REF["models"] == sorted(REF["models"])
    design = match.support(y, data["original"])
    pairs = match.alternatives(scores, data["length"], design)
    for i, model in enumerate(REF["models"]):
        literal = ppe.choices(y, data["original"], scores[:, :, i])[0]
        assert np.array_equal(literal.sum(1), pairs["released"][:, i])
    # Cross-check the evaluation target with the original best-of-K analysis.
    # Error handling for that metric differs from the sampled pair scorer.
    import curves

    raw, details = curves.inputs(DATA, task, check_release=False)
    assert details["scorers"] == REF["models"]
    assert np.array_equal(raw["label"], y)
    utility = match.utility(y, raw["scores"].transpose(1, 2, 0))
    endpoint = np.array(REF["panels"][task]["scores"])[:, -1]
    np.testing.assert_allclose(utility.mean(0), endpoint, atol=1e-10, rtol=0)
    auc = match.auc(y, scores)
    n = len(y)
    assert np.array_equal(np.unique(groups), np.arange(meta["prompts"]))
    rng = np.random.default_rng(SEED + TASKS.index(task))
    # Each simulated file is common to every model. No correctness on a test
    # prompt enters any criterion that chooses a model on its training fold.
    choices = pairs["starts"] + rng.integers(pairs["n"], size=(DRAWS, n))
    draw = pairs["count"][choices].astype(np.float64).transpose(1, 0, 2).reshape(n, -1)
    splits = []
    for _ in range(REPEATS):
        ids = rng.permutation(meta["prompts"]) % FOLDS
        holdout = ids[groups][None, :] == np.arange(FOLDS)[:, None]
        assert np.all(holdout.sum(0) == 1)
        splits.extend(holdout)
    test = np.stack(splits)
    train = ~test
    idx = leader((train @ draw).reshape(len(test), DRAWS, 13))
    selected = np.column_stack(
        [leader(train @ x) for x in [pairs["released"], pairs["mean"], auc, utility]]
    )
    ranks = raw["scores"]
    tops = ranks == ranks.max(2, keepdims=True)
    prob = {(i, j): different(tops[i], tops[j], y) for j in range(13) for i in range(j)}
    rows = []
    for i, mask in enumerate(test):
        assert not set(groups[mask]) & set(groups[~mask])
        active = set(idx[i])
        gaps = [
            [a, b, round(float(d[mask].sum()), 10)]
            for (a, b), d in prob.items()
            if a in active and b in active
        ]
        rows.append(
            dict(
                n=int(mask.sum()),
                disagreements=gaps,
                test_sum=utility[mask].sum(0).round(10).tolist(),
                choices=selected[i].tolist(),
                frequency=np.bincount(idx[i], minlength=13).tolist(),
            )
        )
    return dict(prompts=meta["prompts"], folds=rows)


def report(key, rec):
    rows = rec["folds"]
    assert len(rows) == FOLDS * REPEATS
    n = np.array([row["n"] for row in rows])
    u = np.array([row["test_sum"] for row in rows])
    count = np.array([row["frequency"] for row in rows])
    chosen = np.array([row["choices"] for row in rows])
    assert u.shape == count.shape == (len(n), 13) and chosen.shape == (len(n), 4)
    assert np.all(count >= 0) and np.all(count.sum(1) == DRAWS)
    assert np.all((chosen >= 0) & (chosen < 13))
    assert np.all((u >= 0) & (u <= n[:, None]))
    totals = n.reshape(REPEATS, FOLDS).sum(1)
    assert np.all(totals == (507 if key == "mbpp_plus" else 512))
    curves = np.array(REF["panels"][key]["scores"])
    repeated = u.reshape(REPEATS, FOLDS, 13).sum(1) / totals[:, None]
    assert np.allclose(repeated, curves[:, -1], atol=1e-10, rtol=0)
    weights = count / DRAWS
    fixed = np.take_along_axis(u, chosen, axis=1)
    simulated = (u * weights).sum(1)
    # Conditional probability that two different simulations have distinct winners.
    switch = 1 - (count * (count - 1)).sum(1) / (DRAWS * (DRAWS - 1))
    release_change = 1 - weights[np.arange(len(n)), chosen[:, 0]]
    changed = np.zeros(len(rows))
    for r, row in enumerate(rows):
        mass = 0.0
        for i, j, total in row["disagreements"]:
            assert abs(u[r, i] - u[r, j]) - 1e-8 <= total <= n[r]
            weight = 2 * count[r, i] * count[r, j] / (DRAWS * (DRAWS - 1))
            changed[r] += weight * total
            mass += weight
        assert abs(mass - switch[r]) < 1e-10
    assert np.all(changed <= n * switch + 1e-8)
    values = np.column_stack(
        (fixed, simulated, switch * n, release_change * n, changed)
    )
    names = (
        "released",
        "averaged",
        "auc",
        "direct",
        "redraw",
        "switch",
        "release_change",
        "different_grade",
    )
    return dict(zip(names, np.round(100 * values.sum(0) / n.sum(), 6).tolist()))


if __name__ == "__main__":
    check_grades()
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--raw", action="store_true")
    args.add_argument("--write", action="store_true")
    opts = args.parse_args()
    path = HERE / "crossfit.json"
    if opts.raw:
        ppe.ensure(DATA)
        details = {t: folds(t) for t in TASKS}
    else:
        assert not opts.write
        details = json.loads(path.read_text())["data"]
    results = {t: report(t, details[t]) for t in TASKS}
    out = dict(
        seed=SEED,
        repeats=REPEATS,
        draws=DRAWS,
        models=REF["models"],
        data=details,
        results=results,
    )
    if opts.write:
        path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    assert json.loads(path.read_text()) == out
    for t, r in results.items():
        print(t, " ".join(f"{k}={v:.3f}" for k, v in r.items()))
