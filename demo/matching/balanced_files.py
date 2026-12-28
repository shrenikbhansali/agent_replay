"""Expand an integer quota certificate into full files, without an optimizer.

Each row must use its i-th option exactly counts[i] times. Order is deterministic.
This procedure only constructs a witness. Verification checks every file directly.
"""

import numpy as np


def fill(row, counts, score, a, out):
    n = len(out)
    use = np.flatnonzero(counts)

    # New high gaps go to files with a low accumulated gap. Within a tie,
    # prioritize the difference vector between the two parts of the row.
    def assign(js, cols, priority):
        if len(js) == 1:
            out[cols] = js[0]
            return
        z = row[js]
        low = z.min(axis=0)
        high = z.max(axis=0)
        if np.array_equal(low, high):
            out[cols] = np.repeat(js, counts[js])
            return
        if priority and low[a] != high[a]:
            split = a
        else:
            split = int(np.argmax(high - low))
        mid = (low[split] + high[split]) // 2
        side = z[:, split] > mid
        x, y = js[side], js[~side]
        m = counts[x].sum()
        difference = (counts[x] @ row[x]) * (len(cols) - m) - (counts[y] @ row[y]) * m
        proj = score[cols] @ difference
        if priority and split == a:
            order = np.lexsort((proj, score[cols, a]))
        else:
            order = np.argsort(proj, kind="stable")
        assign(x, cols[order[:m]], priority)
        assign(y, cols[order[m:]], priority)

    assign(use, np.arange(n), True)


def columns(mats, counts, leader):
    """Return a matrix indexed by row and file, storing one legal option per cell."""
    n = int(sum(counts[0]))
    assert 0 < n <= 100000 and 0 <= leader < mats[0].shape[1]
    assert len(mats) == len(counts) and all(len(v) <= 120 for v in mats)
    assert all(
        len(c) == len(v) and min(c) >= 0 and sum(map(int, c)) == n
        for c, v in zip(counts, mats, strict=True)
    )
    sizes = [
        int(np.ptp(v[np.flatnonzero(f), leader]))
        for v, f in zip(mats, counts, strict=True)
    ]
    score = np.zeros((n, mats[0].shape[1]), np.int64)
    out = np.empty((len(counts), n), np.uint8)
    for i in sorted(range(len(counts)), key=lambda i: -sizes[i]):
        v = mats[i]
        fill(v, counts[i], score, leader, out[i])
        score += v[out[i]]
    return out
