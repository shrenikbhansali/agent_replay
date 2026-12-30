"""Post-review diagnostic. No information here was supplied to the reviewers.

Resample selection prompts at fixed released pairs. Preserve all generator rows
of each sampled prompt. Reuse the original held-out folds and scoring code.
Run with OPENBLAS_NUM_THREADS=1 python3 reviews/v4/extensions/prompt_control.py
in a checkout with the local PPE data used by paper/extensions/crossfit.py.
"""

from pathlib import Path
from itertools import combinations
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "paper/extensions"))
import crossfit as c  # noqa: E402
import curves  # noqa: E402

SEED = 20261230


def control(task, baseline):
    x, meta = c.ppe.load(c.DATA, task)
    n, m = meta["n"], meta["prompts"]
    g, y = x["groups"], x["y"]
    scores = x["scores"][:, :, :13]
    d = c.match.support(y, x["original"])
    pairs = c.match.alternatives(scores, x["length"], d)
    assert baseline["models"] == meta["models"][:13]
    raw, details = curves.inputs(c.DATA, task, check_release=False)
    assert details["scorers"] == baseline["models"] and np.array_equal(raw["label"], y)
    top = raw["scores"] == raw["scores"].max(2, keepdims=True)
    prob = {
        (i, j): c.different(top[i], top[j], y) for i, j in combinations(range(13), 2)
    }
    utility = c.match.utility(y, raw["scores"].transpose(1, 2, 0))
    # Regenerate the anonymous partitions, verifying selection and test totals.
    gen = np.random.default_rng(c.SEED + c.TASKS.index(task))
    gen.integers(pairs["n"], size=(c.DRAWS, n))
    stored = baseline["data"][task]["folds"]
    resample = np.random.default_rng(SEED + c.TASKS.index(task))
    totals = np.zeros((m, 13))
    np.add.at(totals, g, pairs["released"])
    report = []
    for _ in range(c.REPEATS):
        fold = gen.permutation(m) % c.FOLDS
        for v in range(c.FOLDS):
            rec = stored[len(report)].copy()
            train = np.flatnonzero(fold != v)
            test = fold[g] == v
            assert not set(g[test]) & set(train)
            assert test.sum() == rec["n"]
            assert c.leader(totals[train].sum(0)) == rec["choices"][0]
            np.testing.assert_allclose(
                utility[test].sum(0), rec["test_sum"], rtol=0, atol=1e-9
            )
            # All models face the same bootstrapped prompts on any given draw.
            z = resample.choice(train, size=(c.DRAWS, len(train)), replace=True)
            w = np.zeros((c.DRAWS, m))
            np.add.at(w, (np.arange(c.DRAWS)[:, None], z), 1)
            assert np.all(w.sum(1) == len(train))
            idx = c.leader(w @ totals)
            np.testing.assert_array_equal(idx[:3], c.leader(totals[z[:3]].sum(1)))
            rec["frequency"] = np.bincount(idx, minlength=13).tolist()
            rec["disagreements"] = [
                [i, j, float(prob[i, j][test].sum())]
                for i, j in combinations(sorted(set(idx)), 2)
            ]
            report.append(rec)
    boot = c.report(task, {"folds": report})
    base = baseline["results"][task]

    def gap(a):
        first, second = np.argsort(-a.mean(axis=0))[:2]
        return round(float(100 * (a[:, first] - a[:, second]).mean()), 6)

    return dict(
        pairs=[base["switch"], base["different_grade"]],
        prompts=[boot["switch"], boot["different_grade"]],
        full_all_slots_gap=gap(c.match.auc(y, scores)),
        full_legal_mean_gap=gap(pairs["mean"] / 5),
    )


if __name__ == "__main__":
    c.ppe.ensure(c.DATA)
    base = json.loads((c.HERE / "crossfit.json").read_text())
    assert (base["seed"], base["draws"], base["repeats"]) == (
        c.SEED,
        c.DRAWS,
        c.REPEATS,
    )
    out = {task: control(task, base) for task in c.TASKS}
    print(json.dumps(out, indent=2, allow_nan=False))
