"""Synthetic integer certificates only. No archive or stored witness is read."""
from copy import deepcopy
from itertools import permutations
import unittest

from rank2 import half_lead as h


def vector(*coordinates, step=1):
    return tuple(step*int(i in coordinates) for i in range(h.MODELS))


def example(leader, mixed=False):
    rows = []
    palette = []
    doubles = []

    def add(base, alt=None, parity=False):
        rows.append((base,) if alt is None else (base, alt))
        palette.append([0, 1] if parity else [0])
        doubles.append(1 if alt is not None and not parity else -1)

    hard = leader == h.LIMITING
    floor = 279 if hard else 289
    for _ in range(floor//10):
        add(vector(leader, step=10))
    add(vector(leader, step=floor % 10))
    if hard:
        free = h.axes(leader)
        # The odd options lift one of the other models by one, with optional
        # two-unit collateral changes compensated by additional double moves.
        for _ in range(3 if mixed else 1):
            add(vector(leader, h.LAST, h.NEXT))
        for j in free:
            a = list(vector(j))
            if mixed:
                a[free[(free.index(j)+1) % len(free)]] += 2
            add(vector(), tuple(a), parity=True)
    for j in range(h.MODELS):
        if j == leader:
            continue
        count = 11 if not hard else 6+int(mixed and j in h.axes(leader))
        for _ in range(count):
            add(vector(), vector(j, step=2))
    return rows, dict(palette=palette, double=doubles)


class Half(unittest.TestCase):
    def test_paired_ties(self):
        y = [True]+[False]*31
        # A repeated legal pair gives five tied or five decisive comparisons.
        s = [[1]*32, [2]+[0]*31, [0]+[2]*31]
        for pairs in ([(0, 1)]*5, [(1, 0)]*5):
            cells, base = h.half_row(y, pairs, s)
            self.assertEqual(base, (5, 10, 0))
            self.assertEqual(cells, (base,))

    def test_upper_integer_parity(self):
        rows, rec = example(h.LIMITING)
        self.assertEqual(h.check_upper(rows)["upper"], 267)
        alt = list(rows)
        alt.append((vector(), vector(h.NEXT)))
        with self.assertRaisesRegex(ValueError, "varies"):
            h.check_upper(alt)
        alt = rows+[(vector(h.NEXT),)]
        with self.assertRaisesRegex(ValueError, "even"):
            h.check_upper(alt)
        # Off-face changes to parity cannot invalidate the bound.
        alt = rows+[(vector(), vector(h.LAST))]
        self.assertEqual(h.check_upper(alt)["upper"], 267)

    def test_every_pair_of_anchor_positions(self):
        rows, rec = example(h.LIMITING, mixed=True)
        proof = h.check_record(rows, h.LIMITING, rec)
        self.assertEqual(proof["parity_patterns"], 1024)
        for a, b in permutations(range(1, h.MODELS), 2):
            rest = iter(h.axes(h.LIMITING))
            order = [h.LIMITING]+[h.LAST if i == a else h.NEXT if i == b else next(rest)
                                  for i in range(1, h.MODELS)]
            attained = h.realize(rows, h.LIMITING, rec, order)
            self.assertGreaterEqual(attained[order[1]], 267)
        order = [h.LIMITING]+h.axes(h.LIMITING)+[h.NEXT, h.LAST]
        attained = h.realize(rows, h.LIMITING, rec, order)
        self.assertEqual(attained[order[1]], 267)
        self.assertEqual(attained[h.LAST], 279)

    def test_normal(self):
        for leader in (0, 1, 12):
            rows, rec = example(leader)
            proof = h.check_record(rows, leader, rec)
            self.assertEqual(proof["double_moves"], 132)
            self.assertEqual(proof["parity_patterns"], 1)

    def test_bad_records(self):
        rows, rec = example(h.LIMITING)
        damaged = deepcopy(rec)
        p = next(i for i, a in enumerate(rec["palette"]) if len(a) == 2)
        damaged["palette"][p] = [0]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            h.check_record(rows, h.LIMITING, damaged)
        damaged = deepcopy(rec)
        damaged["double"][p] = 1
        with self.assertRaisesRegex(ValueError, "reused"):
            h.check_record(rows, h.LIMITING, damaged)
        damaged = deepcopy(rec)
        damaged["double"][-1] = -1
        with self.assertRaisesRegex(ValueError, "range"):
            h.check_record(rows, h.LIMITING, damaged)
        damaged["double"][-1] = 5
        with self.assertRaisesRegex(ValueError, "ordinal"):
            h.check_record(rows, h.LIMITING, damaged)
        damaged["double"][-1] = 0
        with self.assertRaisesRegex(ValueError, "switch"):
            h.check_record(rows, h.LIMITING, damaged)

    def test_multiway(self):
        z = vector()
        lut = {d: i for i, d in enumerate((z, vector(0), vector(2), vector(0, 2)))}
        x = h.reserve([lut], [0, 2], h.LAST)
        self.assertEqual(len(x), 1)
        self.assertEqual(len(x[0][1][0]), 4)

    def test_milp_small(self):
        for i in (h.LIMITING, 8):
            rows, _ = example(i, mixed=True)
            _, witness = h.seek(rows, i, 5)
            self.assertIsNotNone(witness)
            h.check_record(rows, i, witness)


if __name__ == "__main__":
    unittest.main()
