"""A controlled loss change on identical teacher-forced inputs, with balanced tokens."""

from collections import Counter
import numpy as np
from tiebench import hx
from .weight_design import branch

ARMS = ("forkF", "forkL", "allF", "allL", "tailF", "tailL", "sym", "nextF", "nextL")
SEEDS = (142701, 142702, 142703)
PROTOCOL = "3c53da299daba490ecf53d13a713ccaf0358252881c9660cb69092ef7344f02d"


def credit_masks(a, b, tie):
    """Rows by target then display. Row pairs are individual microbatches."""
    assert a and b
    if tie:
        result = branch((a, b))
        assert result is not None
        j = len(result[0])
        assert a[:j] == b[:j] and a[j] != b[j]
    else:
        assert a == b
        j = None
    lengths = (len(a), len(a), len(b), len(b))
    masks = {}
    for name in ARMS:
        rows = []
        for index, m in enumerate(lengths):
            if j is None or name == "sym":
                rows.append([1] * m)
                continue
            toward_first = index in (0, 3)
            value = 2 * int((name[-1] == "F") == toward_first)
            z = [1] * m
            if name.startswith(("fork", "all")):
                z[j] = value
            if name.startswith(("tail", "all")):
                z[j + 1 :] = [value] * (m - 1 - j)
            if name.startswith("next") and j + 1 < min(lengths):
                z[j + 1] = value
            rows.append(z)
        for k in (0, 2):
            assert len(rows[k]) == len(rows[k + 1]) == lengths[k]
            assert all(x + y == 2 for x, y in zip(rows[k], rows[k + 1], strict=True))
        masks[name] = rows
    changed = Counter()
    for a in ("fork", "all", "tail", "next"):
        f = masks[a + "F"]
        l = masks[a + "L"]
        assert f == [l[i] for i in [1, 0, 3, 2]]
        changed[a] = sum(int(x != 1) for v in f for x in v)
    assert changed["fork"] == 4 * int(tie)
    assert changed["all"] == changed["fork"] + changed["tail"]
    return masks, dict(changed), j


def design(records):
    """Each record is a question with two rendered prompts and two accepted answers.

    Duplicate the single winner before calling, then the design is identical on all
    policy-independent examples. Yield a hash of the contract for every policy.
    """
    counts = Counter()
    touched = Counter()
    inputs = []
    weights = {a: [] for a in ARMS}
    groups = []
    forks = []
    bills = []
    for uid, p, q, a, b, kind in records:
        assert p and q and p != q and kind in ("tie", "only0", "only1")
        masks, changed, j = credit_masks(a, b, kind == "tie")
        if j is not None:
            forks.append(j)
        align = [(p, a), (q, a), (p, b), (q, b)]
        inputs.append((uid, hx(p), hx(q), hx(a), hx(b), kind))
        for name in masks:
            weights[name].append(hx(masks[name]))
        groups.append((align, masks))
        counts[kind] += 1
        touched.update(changed)
        bills.append(
            (2 * (len(p) + len(q)), 2 * (len(a) + len(b)), max(len(p), len(q)) + max(len(a), len(b)))
        )
    assert forks and len(groups) == len(set(x[0] for x in inputs)) and len(groups) % 2 == 0
    total = sum(z[1] for z in bills)
    assert all(len(weights[a]) == len(groups) for a in ARMS)
    assert touched["fork"] == 4 * len(forks)
    proof = dict(
        steps=len(groups) // 2,
        n=4 * len(groups),
        total_answers=total,
        total_context=sum(z[0] for z in bills),
        longest=max(z[2] for z in bills),
        counts=dict(counts),
        touched=dict(touched),
        percent={z: 100 * v / total for z, v in touched.items()},
        median_common=float(np.median(forks)),
        mean_common=float(np.mean(forks)),
        first_response=sum(int(j == 0) for j in forks),
        schedule=hx(inputs),
        assignments={k: hx(z) for k, z in weights.items()},
    )
    return groups, proof


def assemble(groups, arm):
    rows = []
    assert arm in ARMS
    for align, masks in groups:
        for (p, t), w in zip(align, masks[arm], strict=True):
            assert len(t) == len(w)
            rows.append((p, t, w))
    for i in range(0, len(rows), 8):
        block = rows[i : i + 8]
        assert len(block) == 8 and sum(len(t) for p, t, w in block) == sum(sum(w) for p, t, w in block)
    return rows
