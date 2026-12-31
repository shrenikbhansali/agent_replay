"""Compare every budget against exhaustive, explicit perturbations of small panels."""
from itertools import product
import json
import random
import unittest

import numpy as np

from rank2.change_check import check


def exhaustive(values, baseline, groups):
    n, d = len(baseline), len(baseline[0])
    totals = list(map(sum, zip(*baseline)))
    pairs = {(a, b): dict(a=a, b=b, gap=x-y)
             for a, x in enumerate(totals) for b, y in enumerate(totals) if x > y}
    for record in pairs.values():
        for kind in ("rematch", "delete", "replace", "prompt"):
            record[kind] = dict(weak=None, strict=None, tie=None)

    def score(kind, cost, rows):
        sums = list(map(sum, zip(*rows)))
        for (a, b), rec in pairs.items():
            delta = sums[b] - sums[a]
            for label, ok in (("strict", delta > 0), ("tie", delta == 0), ("weak", delta >= 0)):
                old = rec[kind][label]
                if ok and (old is None or old > cost):
                    rec[kind][label] = cost

    for selected in product(*values):
        changed = [i for i in range(n) if selected[i] != baseline[i]]
        score("rematch", len(changed), selected)
        score("prompt", len({groups[i] for i in changed}), selected)
    for freq in product(range(3), repeat=n):
        chosen = [row for row, count in zip(baseline, freq) for _ in range(count)]
        if chosen and 2 not in freq:
            score("delete", freq.count(0), chosen)
        if len(chosen) == n:
            score("replace", freq.count(0), chosen)
    return dict(rows=n, models=d, prompts=len(set(groups)), pairs=list(pairs.values()))


def locked(margins):
    baseline = [(max(0, m), max(0, -m)) for m in margins]
    return check([[r] for r in baseline], baseline, range(len(baseline)))["pairs"][0]


class Change(unittest.TestCase):
    def test_exhaustive_margins(self):
        # Includes release ties, singletons, fixed leaders and negative gains.
        for n in range(1, 5):
            for margins in product(range(-2, 3), repeat=n):
                baseline = [(max(0, m), max(0, -m)) for m in margins]
                values = [[(1, 1), r] for r in baseline]
                groups = [i % 2 for i in range(n)]
                self.assertEqual(check(values, baseline, groups), exhaustive(values, baseline, groups))

    def test_joint_vectors(self):
        rng = random.Random(83)
        for n in range(1, 6):
            for _ in range(30):
                def row():
                    return tuple(rng.randrange(6) for _ in range(3))
                baseline = [row() for _ in range(n)]
                values = [[row() for _ in range(rng.randrange(3))] + [r, r] for r in baseline]
                groups = [str(rng.randrange(3)) for _ in range(n)]
                got = check([np.asarray(v, dtype=np.uint8) for v in values],
                            np.asarray(baseline, dtype=np.uint8), np.asarray(groups))
                self.assertEqual(json.loads(json.dumps(got)), exhaustive(values, baseline, groups))

    def test_jumps_and_prompt(self):
        record = check([[(1, 0), (0, 1)]], [(1, 0)], [1])["pairs"][0]
        self.assertEqual(record["rematch"], dict(weak=1, strict=1, tie=None))
        self.assertEqual(record["delete"], dict(weak=None, strict=None, tie=None))
        self.assertEqual(record["replace"], record["delete"])
        # Need a *negative* gain to hit equality after jumping over it.
        r = [(4, 0), (0, 1)]
        record = check([[v, (0, 0)] for v in r], r, ["g", "g"])["pairs"][0]
        self.assertEqual(record["rematch"], dict(weak=1, strict=1, tie=2))
        self.assertEqual(record["prompt"], dict(weak=1, strict=1, tie=1))
        self.assertEqual(record["delete"], dict(weak=1, strict=1, tie=None))
        self.assertEqual(locked([3, 2, -2])["delete"], dict(weak=1, strict=2, tie=1))
        self.assertEqual(locked([1, 1, 0])["delete"], dict(weak=2, strict=None, tie=2))

    def test_frequency_cap(self):
        # Only the two-copy constraint prevents a reversal here.
        self.assertEqual(locked([3, 3, 3, -1])["replace"], dict(weak=None, strict=None, tie=None))
        self.assertEqual(locked([5, -2, 3, -3])["replace"], dict(weak=1, strict=1, tie=2))
        self.assertEqual(locked([5, -2, 3, -3, 0])["replace"], dict(weak=1, strict=1, tie=1))

    def test_large_integers(self):
        h = 10**30
        self.assertEqual(locked([h+5, -h-2, h+3, -h-3])["replace"],
                         dict(weak=1, strict=1, tie=2))
        r = [(h, 0), (0, 7), (0, 1)]
        values = [[v, (0, 0)] for v in r]
        self.assertEqual(check(values, r, [0, 0, 1]), exhaustive(values, r, [0, 0, 1]))

    def test_tied_release_and_model_axes(self):
        for d in (13, 16):
            row = [1] + [2] * (d - 1)
            z = check([[row]], [row], [0])
            self.assertEqual([(p["a"], p["b"]) for p in z["pairs"]], [(a, 0) for a in range(1, d)])
            self.assertEqual(check([[[1] * d]], [[1] * d], [1])["pairs"], [])

    def test_malformed(self):
        for v, b, g in [
                ([], [], []), ([[]], [(2, 3)], [1]), ([[(0, 0)]], [(1, 2)], [1]),
                ([[(0, 0)]], [(0., 0)], [2]), ([[(0, 0)]], [(False, 0)], [0]),
                ([[(0, 0)]], [(0, 0)], []), ([[(0, 0), (1,)]], [(0, 0)], [0]),
                ([[(0, 0), (-1, 0)]], [(0, 0)], [0])]:
            with self.assertRaises(ValueError):
                check(v, b, g)


if __name__ == "__main__":
    unittest.main()
