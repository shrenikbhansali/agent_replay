"""Check the blinded sorting and the adaptation from leading dimensions to arrays."""

import numpy as np
from chooser_release import check as released, report, grades, d, c, lr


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
        names = lr.d.ARMS
        expanded = {
            k: trial[arm] for k, arm in zip(names, (*d.ARMS, "Shared"), strict=True)
        }
        blinded = grades(task, expanded, names)
        assert all(
            np.array_equal(blinded[k][:, :, 0], result[k][:, :, 0])
            for k in ("full", "choices")
        )
        restored = released.grades(task, blinded, f, names)
        ref = lr.analysis.compute(expanded, (-1, 1), draws=100)
        replay = lr.analysis.compute(restored, (-1, 1), draws=100)
        for scope in ("contrast", "levels"):
            for tag, v in ref[scope].items():
                for key in ("fits", "mean"):
                    released.close(replay[scope][tag][key], v[key])
        assert abs(replay["contrast"]["correct_raw"]["mean"]) < 1e-12
    for i in range(50):
        counts = rng.multinomial(1139, np.ones(16) / 16).reshape(4, 4)
        stats = released.letter_design(counts)
        src = np.repeat(
            np.array(list(np.ndindex(counts.shape))), counts.ravel(), axis=0
        )
        ab, ba = map(
            lambda ys: dict(enumerate([[int(z // 2), int(z % 2)] for z in ys])), src.T
        )
        arms, tally = lr.d.mixtures(ab, ba)
        assert tally == stats["counts"]
        released.close(stats["b"], {k: lr.d.gap(q) for k, q in arms.items()})
    lr.analysis.test()
    released.examples()
    print(
        "Verified orientation and point estimates against raw records on three synthetic tasks."
    )


if __name__ == "__main__":
    test()
