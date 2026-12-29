"""Check stable choice, position, letter, equality and order interventions by enumeration."""

from itertools import product
import numpy as np
from . import chooser_checks as ck, chooser_plan as design


def example():
    xs = list(product((-1.0, 0.0, 1.0), repeat=4))
    uid = list(map(str, range(len(xs))))
    vals = np.array([[v, 0, 3, 2, 8] for x in xs for v in x])
    idx, slot, z, delta = ck.decisions("ms24", uid, vals)
    for i, example in enumerate(xs):
        coin = set()
        for j, v in enumerate(example):
            label, view = divmod(j, 2)
            marked = idx[i, label, view]
            if v == 0:
                coin.add(marked)
                continue
            expect = "A" if v > 0 else "B"
            title = ("AB" if not label else "BA").index(expect)
            assert marked == ([0, 1] if not view else [1, 0])[title]
            assert slot[i, label, view] == title
        assert len(coin) <= 1
        for label in range(2):
            y = idx[i, label].tolist()
            assert z[i, label] == (1 if y == [0, 1] else -1 if y == [1, 0] else 0)
    ids = [str(i) for i in range(1139)]
    # Always producing A gives opposite signed pressure in the two labelings.
    table = np.array([[2, 1, 3, 2, 11]] * (4 * len(ids)))
    choices, stats, both = ck.summarize("ms24", ids, table, [11, 15])
    assert stats["AB"]["b"] == 1 and stats["BA"]["b"] == -1 and both["b_balanced"] == 0
    assert stats["AB"]["unforced_pct"] == 100
    assert np.array_equal(choices[0], [[0, 1], [1, 0]])
    assert np.all(choices == choices[0])


def assignments():
    pairs = {}
    tr = []
    for i in range(5088):
        uid = str(i)
        if i < 1139:
            pairs[uid] = ([0, 0], [1, 1], [0, 1], [1, 0], [0, 1])[i % 5]
            y = [[1, 2, 3], [4, 3]]
        else:
            y = ([[1], []], [[], [2]], [[5], [5]])[i % 3]
        tr.append([uid, [[i, 123], [i, 456]], y, 0])
    e = list(pairs.values())
    n = e.count([0, 1])
    r = e.count([1, 0])
    v = dict(first=n, last=r, b=(n - r) / len(e))
    for s, mode in product(design.SEEDS, design.KINDS):
        results = {a: design.prepare(tr, pairs, s, mode, a) for a in design.ARMS}
        rows = {a: b[0] for a, b in results.items()}
        plan = {a: b[1] for a, b in results.items()}
        design.audit(tr, pairs, s, mode, rows, plan, v)
        for arm, h in rows.items():
            assert plan[arm]["steps"] == (636 if mode == "paired" else 318)
            assert all(t == [1, 2, 3] or t == [4, 3] or len(t) == 1 for q, t, _ in h)
    print("Verified all letter ties and six paired or single training schedules.")


if __name__ == "__main__":
    example()
    assignments()
