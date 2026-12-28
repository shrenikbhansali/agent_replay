"""Does passing a binary screen guarantee the existence of a majority winner?"""

import json
from math import lcm
from pathlib import Path

import numpy as np
import verify_majority as a

HERE = Path(__file__).resolve().parent


def check(root=HERE):
    key = "original_ifeval"
    info = json.loads((root / "panels.json").read_text())[key]
    with np.load(root / (key + ".npz"), allow_pickle=False) as f:
        rows = a.read_rows(f, info)
    target = info["names"].index("Athene-RM-8B")
    assert target == 2
    condition = a.screen(rows, target)
    assert min(v[0] for v in condition.values()) > 1
    loss = a.exclude(rows, target, info["exclusions"][str(target)])
    T = 2 * lcm(*map(len, rows))
    n = T // 2 + 1
    result = {}
    # A different probability distribution for each head-to-head comparison.
    for j in condition:
        loads = np.zeros(n, dtype=np.int64)
        for scores in rows:
            x = scores[:, target] - scores[:, j]
            ranked = np.argsort(-x, kind="stable")
            available = np.repeat(ranked, T // len(x))[:n]
            idx = np.argsort(loads, kind="stable")
            loads[idx] += x[available]
            assert np.bincount(available).max() * len(x) <= T
        result[str(j)] = int(loads.min())
        assert result[str(j)] >= 1
    assert len(result) == 12
    return dict(
        numerator=n,
        denominator=T,
        minima=result,
        exclusion=loss,
        screen=str(min(v[0] for v in condition.values())),
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    print(json.dumps(check(), sort_keys=True))
