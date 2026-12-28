"""Public regression cases and exact enumeration with heterogeneous masses."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product, combinations_with_replacement
import unittest
import numpy as np

import tight
from score_columns import signed
from question_law import upper
from forms import describe
from rounding import best
from binary_law import independent
from audit_question import verify, A, B, OTHER


def pairs():
    # Two independent within-row options for the coordinate labels. Weight
    # multiples are represented by distinct identical copies of the option.
    gaps = list(product(range(-1, 2), repeat=2))
    for x, y in combinations_with_replacement(gaps, 2):
        for n in range(1, 4):
            row = np.array(
                [[1, 1 - g[0], 1 - g[1]] for g in [x] * n + [y] * (4 - n)],
                dtype=np.uint8,
            )
            yield row, n, x, y


def exact(z, h):
    # With two support points per row the probability of the upper-left
    # cell determines a 2x2 coupling. The objective is affine in that cell.
    _, n, x, y = z
    _, m, a, b = h
    win = [int(min(s + u, t + v) >= 1) for (s, t), (u, v) in product((x, y), (a, b))]
    candidates = []
    for w in [max(0, n + m - 4), min(n, m)]:
        r = [w, n - w, m - w, 4 + w - n - m]
        assert sum(r) == 4 and min(r) >= 0
        candidates.append(Q(sum(c * v for c, v in zip(win, r, strict=True)), 4))
    return max(candidates)


def full():
    out = Counter()
    for x, y in product(pairs(), repeat=2):
        v = tight.compute([x[0], y[0]], 0)
        truth = exact(x, y)
        cap = Q(v["bound"])
        assert truth <= cap
        out["tested"] += 1
        if x[1] != 2 or y[1] != 2:
            out["nonuniform"] += 1
        if v["upper"][0] == v["upper"][1]:
            out["both_binding"] += 1
        if v["status"] != "open":
            assert truth == cap
            out["certified"] += 1
        elif truth == cap:
            out["uncertified_sharp"] += 1
        else:
            out["loose_bound"] += 1
    assert out["tested"] == 135**2
    assert (
        out["certified"] + out["uncertified_sharp"] + out["loose_bound"]
        == out["tested"]
    )
    print(dict(out), flush=True)
    return out


class Test(unittest.TestCase):
    def test_unsigned(self):
        for dtype in (np.uint8, np.int8, np.uint16, np.uint64, bool, np.int64):
            rows = [np.array([[0, 1]], dtype=dtype)]
            self.assertEqual(tight.compute(rows, 0)["bound"], "0")
            self.assertEqual(Q(best(rows, 0)["upper"]), 0)
            self.assertEqual(Q(describe(rows, 1, 0, [1])["mean"]), -1)
            z = independent(rows, [1], 1, 0)
            self.assertEqual(z["strict_bound"], [0, 0])
        with self.assertRaises(ValueError):
            signed([np.array([[2**64 - 1, 0]], np.uint64)])
        with self.assertRaises(ValueError):
            signed([np.array([[0.5, 1.25]])])

    def test_fractional_remainder_and_boundary(self):
        # Last rounded contribution has a nonintegral mean. Exactly six
        # Bernoulli rows provide 2 units, equal to the required width.
        q = [[0, 0, 1, -5]] * 5 + [[0, 1, 1, -5], [-2, -2, 0, -5]]
        rows = [np.array([[6, 6 - g, 2] for g in v], np.uint8) for v in q]
        z = tight.compute(rows, 0)
        self.assertEqual(Q(z["bound"]), Q(3, 4))
        r = z["proportional"]
        self.assertTrue(r["holds"])
        self.assertEqual(Q(r["capacity"]), r["width"])
        self.assertEqual(r["width"], 2)
        # Independent explicit four-file construction. Allocate one mass
        # unit per column, with the last row taking -2, -2, 0, -5.
        files = np.array(
            [[1, 0, 0, -5]] * 2
            + [[0, 1, 0, -5]] * 2
            + [[0, 0, 1, -5], [1, 1, 0, -5], [-2, -2, 0, -5]]
        )
        self.assertTrue(
            all(sorted(g) == sorted(v) for g, v in zip(files, q, strict=True))
        )
        self.assertEqual(files.sum(0).tolist(), [1, 1, 1, -35])
        ds = [Counter(v) for v in q]
        self.assertEqual(upper(ds, 1), Q(3, 4))

    def test_insufficient(self):
        # A single winning conditional branch at p=1/2 is no certificate
        # that 1/2 is an upper bound.
        self.assertEqual(upper([Counter([1, 1, 1, 0])], 1), Q(3, 4))
        s = [np.array([[2, 0], [1, 2]], np.int64)]
        self.assertEqual(tight.compute(s, 0)["status"], "open")

    def test_corruption(self):
        q = [[0, 0, 1, -5]] * 5 + [[0, 1, 1, -5], [-2, -2, 0, -5]]
        v = [
            np.array(
                [
                    [6 - g if i == A else 6 if i == B else 2 for i in range(13)]
                    for g in r
                ],
                np.int64,
            )
            for r in q
        ]
        cert = dict(
            order=[A] + [j for j in OTHER if j != A],
            p="3/4",
            k=1,
            aux=list(range(6)),
            priority=None,
        )
        self.assertEqual(verify(v, cert, expected=Q(-8))["reserve"], 6)
        for overrides in [
            dict(p="2/3"),
            dict(k=2),
            dict(aux=[0] * 6),
            dict(aux=[0, 1, 2, 3, 4]),
            dict(aux=list(range(7))),
            dict(order=OTHER),
        ]:
            with self.assertRaises(AssertionError):
                verify(v, dict(cert, **overrides), expected=Q(-8))


if __name__ == "__main__":
    unittest.main()
