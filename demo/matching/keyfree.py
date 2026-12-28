"""Does a prespecified model win under an order law built from its answers alone?"""

from fractions import Fraction as Q
from math import lcm
from hashlib import sha256

import numpy as np
import binary_law as law
import binary_report as graded


def frequencies(choices):
    """Original option index for each permutation of one question. No correctness needed."""
    x = np.asarray(choices)
    if x.ndim != 1 or x.dtype.kind not in "iu" or len(x) not in (6, 24, 120):
        raise ValueError("Expected one integer answer for every ordering")
    n = {6: 3, 24: 4, 120: 5}[len(x)]
    if x.min() < 0 or x.max() >= n:
        raise ValueError("Invalid option")
    z = x.astype(np.int64)
    a = np.bincount(z, minlength=n)[z]
    # A second derivation without indexing with an answer number.
    assert np.array_equal(a, (z[:, None] == z).sum(axis=0))
    return a


def design(m, sizes):
    """Design each column separately, before seeing *any* score table."""
    width = m.shape[1]
    counts, agree = [], []
    start = 0
    for size in sizes:
        block = m[start : start + int(size)]
        assert len(block) == size
        counts.append(
            np.stack([frequencies(block[:, j]) for j in range(width)], axis=1)
        )
        agree.append((block == block[0]).astype(np.int64))
        start += int(size)
    assert start == len(m)
    output = {"frequency": counts, "reverse": [-a for a in counts], "original": agree}
    stamps = {}
    for name, seq in output.items():
        code = sha256()
        for s in seq:
            s.setflags(write=False)
            code.update(s.astype("<i8").tobytes())
        stamps[name] = code.hexdigest()
    return output, stamps


def audit(stat):
    """Independent quota check by counting members of every equivalence class."""
    head, tail = law.split(stat)
    for h in np.unique(stat):
        group = stat == h
        num = int(group.sum())
        total = max(0, min(3 * num, 2 * len(stat) - 3 * int((stat > h).sum())))
        assert np.all(head[group] * 3 * num == (head[group] + tail[group]) * total)
    assert (head >= 0).all() and (tail >= 0).all()
    assert np.ptp(head + tail) == 0 and head.sum() == 2 * tail.sum()
    assert np.all(
        2 * head * tail.sum() * len(stat) + tail * head.sum() * len(stat)
        == 3 * head.sum() * tail.sum()
    )


def subset_mask(z, subset):
    retain = np.ones(len(z["sizes"]), dtype=bool)
    if subset != "all":
        retain &= ~z["flag"]
    if subset == "clean":
        retain &= ~np.logical_or.reduceat(z["tie"].any(1), z["start"])
    assert subset in ("all", "clean", "unflagged")
    return retain


def analyze(z, frozen, subset, target, *, full=True):
    rows, gaps, meta = graded.select(z, subset, "whole")
    n = len(rows)
    mask = subset_mask(z, subset)
    stats = {
        k: [u for u, keep in zip(v, mask, strict=True) if keep]
        for k, v in frozen.items()
    }
    assert len(stats["frequency"]) == n
    den = lcm(*map(len, rows))
    expected = sum(a.sum(0) * (den // len(a)) for a in rows)
    order = np.argsort(-expected, kind="stable").tolist()
    native = sum(a[0] for a in rows)
    ks = [1, (n + 99) // 100, (n + 49) // 50]

    def test(b, main):
        others = [j for j in order if j != b]
        a = others[0]
        gain = Q(int(expected[a] - expected[b]), den)
        independent, probs = law.product(rows, ks, b, a, None)
        assert Q(independent["mean"][str(a)]) == -gain
        result = {}
        for mode in (
            ["frequency", "grade", "original", "reverse", "margin"]
            if main
            else ["frequency", "grade"]
        ):
            arr = stats.get(mode, gaps)
            if mode in stats:
                for v in arr:
                    audit(v[:, b])
            doc = law.one_coin(
                rows, b, a, ks, "grade" if mode == "grade" else "margin", arr
            )
            for j in others:
                assert 2 * Q(doc["high"]["mean"][str(j)]) + Q(
                    doc["low"]["mean"][str(j)]
                ) == 3 * Q(independent["mean"][str(j)])
            result[mode] = doc
        return dict(
            rival=a,
            deficit=str(gain),
            strictly_higher=int((expected > expected[b]).sum()),
            lead_ties=int((expected == expected[a]).sum()),
            leader_unique=bool((expected == expected[a]).sum() == 1),
            test=bool(
                gain > 0
                and (expected == expected[a]).sum() == 1
                and probs[0][1] < Q(1, 10)
                and result["frequency"]["tests"][0]["majority"] == "yes"
            ),
            shared=law.shared(rows, ks, b, a) if main else None,
            independent=[law.interval(*p[:2]) for p in probs],
            native_gap=int(native[b] - max(native[others])),
            results=result,
        )

    return dict(
        questions=meta,
        target=target,
        k=ks,
        order=order,
        native=native.tolist(),
        means=[str(Q(int(v), den)) for v in expected],
        laws={
            str(j): test(j, j == target)
            for j in range(len(order))
            if full or target == j
        },
    )
