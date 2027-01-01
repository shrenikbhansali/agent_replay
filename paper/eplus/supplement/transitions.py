"""Descriptive matched-fit and cross-fit differences. Macro average across tasks."""

import numpy as np
from pathlib import Path
from itertools import combinations


def compare(m):
    h = Path(__file__).resolve().parent

    def task(d, a, t):
        k = d["keep_" + t][:, :, :, 1:, 0].astype(float)
        r = d["redraw_" + t][:, :, :, 1:, 0].astype(float)
        for arm in ("keep", "redraw", "remove"):
            z = d[arm + "_" + t]
            for j, name in enumerate(["no", "good", "bad"]):
                for col, key in [(0, "correct"), (1, "wrong"), (4, "valid")]:
                    if name == "no" and col:
                        continue
                    assert np.array_equal(
                        z[:, :, :, j, col].mean(-1),
                        a[arm + "_" + t + "_" + name + "_" + key],
                    )
        gain = r - k
        cross = np.mean(
            [np.mean(k[i] != k[j]) for i, j in combinations(range(len(k)), 2)]
        )
        return [np.mean(gain > 0), np.mean(gain < 0), np.mean(gain != 0), cross]

    with np.load(h / ("displays_" + m + ".npz")) as d, np.load(
        h / ("advice_" + m + ".npz")
    ) as a:
        return 100 * np.mean([task(d, a, t) for t in ("gsm", "svamp", "tab")], 0)


if __name__ == "__main__":
    for m in ["qwen3", "o37"]:
        print(m, compare(m))
