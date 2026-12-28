"""Counterexamples to interpreting separate pairwise optima as a common win."""

import contextlib
from copy import deepcopy
import io
from itertools import product
import unittest

import numpy as np
import champion as ch
import check_champion as audit


def problem(parts):
    n = np.array(list(map(len, parts)))
    scores = np.concatenate(parts)
    edits = np.concatenate([[0] + [2] * (k - 1) for k in n])
    block = ch.merge([dict(count=scores, n=n, slots=edits)], "official")
    names = list(map(str, range(scores.shape[1])))
    rows = [(np.array(x), 0, np.array([0] + [2] * (len(x) - 1))) for x in parts]
    with contextlib.redirect_stdout(io.StringIO()):
        report, vectors = ch.solve(names, block)
    audit.verify(rows, names, block["den"], report, vectors)
    return rows, names, block, report, vectors


class ChampionTest(unittest.TestCase):
    def test_no_joint_win(self):
        matrix = np.array([[3, 1, 5], [3, 5, 2]])
        self.assertTrue((matrix[:, 0, None] > matrix[:, 1:]).any(axis=0).all())
        *_, r, v = problem([matrix])
        self.assertEqual(r["winners"], 2)
        self.assertEqual(r["targets"][0]["status"], "impossible")
        self.assertLess(r["targets"][0]["upper"], 1)

    def test_compromise_not_integral(self):
        # Target 0 wins under a mixture and loses under each realized test.
        *_, r, v = problem([[[4, 0, 5], [4, 5, 0]]])
        self.assertEqual(r["targets"][0]["status"], "unresolved")
        self.assertGreaterEqual(r["targets"][0]["upper"], 1)

    def test_all_tied(self):
        *_, r, v = problem([[[3, 3, 3], [4, 4, 4]], [[1, 1, 1]]])
        self.assertEqual(r["excluded"], 3)
        self.assertEqual(r["covariance"]["row_edits"], 0)

    def test_exhaustive_integer_bounds(self):
        gen = np.random.default_rng(2026)
        for _ in range(18):
            parts = [gen.integers(0, 6, size=(k, 4)) for k in (3, 2, 4, 1, 3)]
            rows, names, b, r, v = problem(parts)
            paths = list(product(*[range(len(row)) for row in parts]))
            cost = np.count_nonzero(paths, axis=1)
            val = sum(p[w] for p, w in zip(parts, np.array(paths).T, strict=True))
            for j, cell in enumerate(r["targets"]):
                gap = val[:, j] - np.delete(val, j, axis=1).max(1)
                self.assertLessEqual(cell["best"]["margin"], gap.max())
                self.assertLessEqual(gap.max(), cell["upper"])
                if cell["status"] == "winner":
                    truth = cost[gap > 0].min()
                    self.assertLessEqual(cell["lower_cost"], truth)
                    self.assertLessEqual(truth, cell["cheap"]["row_edits"])

    def test_alterations_fail(self):
        rows, names, b, r, v = problem([[[1, 2, 3], [4, 3, 2]]])
        for k in ("margin", "slot_edits", "fingerprint"):
            changed = deepcopy(r)
            changed["targets"][0]["best"][k] = None
            with self.assertRaises(AssertionError):
                audit.verify(rows, names, b["den"], changed, v)
        for k in ("certificate", "cost_certificate"):
            changed = deepcopy(r)
            changed["targets"][0][k]["numerator"] += 1
            with self.assertRaises(AssertionError):
                audit.verify(rows, names, b["den"], changed, v)
        v["best_0"][0] = -1
        with self.assertRaises(AssertionError):
            audit.verify(rows, names, b["den"], r, v)


if __name__ == "__main__":
    unittest.main()
