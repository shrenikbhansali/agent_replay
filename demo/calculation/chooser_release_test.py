"""Check the blinded sorting and the adaptation from leading dimensions to arrays."""

import numpy as np
from chooser_release import check as released, report, grades, d, c


def test():
    rng = np.random.default_rng(64211)
    assert c.MAINS == released.MAINS and c.ALL == released.JUDGES
    assert d.WRITERS == released.WRITERS and d.ARMS == released.ARMS
    for task, (n, h) in released.TASKS.items():
        gold_a, gold_b = rng.integers(2, size=(2, n))
        hidden = np.zeros(n, dtype=bool)
        hidden[rng.permutation(n)[:h]] = True
        gold_b[hidden] = 1 - gold_a[hidden]
        conflict = (gold_a != gold_b) & ((rng.random(n) < 0.7) | hidden)
        core = dict(hidden=hidden, solver_a=gold_a, solver_b=gold_b, conflict=conflict)
        trial = {}
        f = 3
        for arm in d.ARMS:
            aa = {k: np.tile(v, (f, 1)) for k, v in core.items()}
            answer = rng.integers(3, size=(2, f, n))
            for j in (0, 1):
                aa[f"full{j}"] = answer[j] == 1
                value = np.where(
                    gold_a[hidden] == 1, answer[j][:, hidden], answer[1 - j][:, hidden]
                )
                aa[f"value_{j}"] = value == 1
                aa[f"wrong_{j}"] = value == 2
                aa[f"true_steps_{j}"] = (value == 1) & (rng.random((f, h)) < 0.75)
                aa[f"false_steps_{j}"] = (value == 2) & (rng.random((f, h)) < 0.75)
            trial[arm] = aa
        result = grades(task, trial)
        ref = report.metrics.summarize(trial, 1, 18, 100)
        out = released.outcomes(task, result, 3, 1, 100)
        assert ref["joint"] == out["joint"]
        for k in ("effects", "levels"):
            for tag, v in ref[k]["values"].items():
                for fld in ("fits", "mean"):
                    released.close(out[k]["values"][tag][fld], v[fld])
    released.examples()
    print(
        "Verified orientation and point estimates against raw records on three synthetic tasks."
    )


if __name__ == "__main__":
    test()
