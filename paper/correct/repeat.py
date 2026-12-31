"""Exploratory cross-seed audit of disagreement, using the same held-out displays."""

import os
from itertools import permutations
import numpy as np
from paired import HERE, d, sr, load, load_json, save_json, sha256_file, hx


def compare(a, b, indices):
    """Each cell is a binary grade. Different seed pairs avoid shared noise."""

    def diff(i, j):
        delta = (b[i] - a[i]) * (b[j] - a[j])
        cross = (abs(a[i] - b[j]) + abs(b[i] - a[j])) * 0.5
        within = (abs(a[i] - a[j]) + abs(b[i] - b[j])) * 0.5
        assert np.array_equal(cross - within, delta)
        return [cross.mean(), within.mean(), delta.mean()]

    return np.mean([diff(i, j) for i, j in permutations(indices, 2)], axis=0) * 100


def summarize(sets):
    idx = list(range(5))

    def avg(ids):
        return np.mean([compare(a, b, ids) for a, b in sets], axis=0)

    return dict(
        values=avg(idx).tolist(),
        omit_one=[float(avg([i for i in idx if i != s])[2]) for s in idx],
        per_task=[compare(a, b, idx).tolist() for a, b in sets],
    )


def run(reader):
    path = HERE.parents[1] / "results/v4/award" / f"suggest-{reader}-o332.json"
    report = load_json(path)
    _, _, ref, x, y = sr.context(reader)
    assert hx(ref) == report["pack"]
    data = [
        [
            load(reader, s, arm, ref, x, y, report["jobs"][arm][i])
            for i, s in enumerate(d.SEEDS)
        ]
        for arm in ["keep", "redraw"]
    ]
    out = {}
    for mode in ["advice", "none", "sample"]:
        panels = []
        for t in d.TASKS:
            ab = []
            for rows in data:
                if mode == "sample":
                    vals = [r[t][1] for r in rows]
                elif mode == "none":
                    vals = [r[t][0][:, :, 0, 0] for r in rows]
                else:
                    vals = [r[t][0][:, :, 1:, 0] for r in rows]
                ab.append(np.stack(vals))
            panels.append(ab)
        out[mode] = summarize(panels)
    return out


if __name__ == "__main__":
    result = {r: run(r) for r in d.READERS}
    result.update(
        order=["cross", "within", "excess"],
        job=os.environ.get("SLURM_JOB_ID"),
        script=sha256_file(__file__),
        inputs=sha256_file(HERE / "paired.py"),
    )
    target = HERE / "repeat.json"
    if target.exists():
        prev = load_json(target)
        for r in d.READERS:
            assert result[r] == prev[r]
    else:
        save_json(target, result)
    print(hx(result))
