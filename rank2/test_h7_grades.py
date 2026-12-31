"""Synthetic H7 label tests. No archive, scheduler or model imports are needed."""

from fractions import Fraction as Q
from itertools import product
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import h7_grades as audit


def metric(y, scores):
    """Independent direct top-tie means and pass/fail pair comparisons."""
    n, t = y.shape
    f, a = Q(0), []
    counts = tuple(map(int, y.sum(1)))
    for r, p in enumerate(counts):
        ds = []
        for j in (0, 1):
            row = scores[r, :, j]
            tied = row == max(row)
            f += (1-2*j) * Q(int(y[r, tied].sum()), n*int(tied.sum()))
            if 0 < p < t:
                wins = sum(int(row[i] > row[h])*2 + int(row[i] == row[h])
                           for i in range(t) if y[r, i] for h in range(t) if not y[r, h])
                ds.append(Q(wins, 2*p*(t-p)))
        if ds:
            a.append(ds[1] - ds[0])
    return f, sum(a)/len(a) if a else None, counts, tuple(0 < p < t for p in counts)


def possibilities(y, s, same, editable):
    unique = np.argwhere(editable & (np.arange(y.shape[1]) == same))
    for bits in product((0, 1), repeat=len(unique)):
        x = y.copy()
        for (r, h), flip in zip(unique, bits):
            if flip:
                x[r, same[r] == h] ^= 1
        n = int((x != y).any(1).sum())
        yield (sum(bits), n, *metric(x, s))


def first(z, column=0):
    return min((v[column] for v in z), default=None)


class LabelAudit(unittest.TestCase):
    def crosscheck(self, y, s, same, alt):
        z = audit.analyze(y, s, same, alt)
        json.dumps(z, allow_nan=False)
        for case, g, edit in [
            ("released", y, np.ones_like(y, bool)),
            ("hybrid", np.where(alt >= 0, alt, y).astype(np.uint8), alt < 0)
        ]:
            all_rows = list(possibilities(g, s, same, edit))
            _, _, low, auc_gap, counts, mask = all_rows[0]
            f = z[case]["full_prm_minus_sky"]
            self.assertEqual(f["exact_gap"], str(low))
            self.assertEqual(f["bounds"], [float(fn(q[2] for q in all_rows)) for fn in (min, max)])
            for index, unit in enumerate(("texts", "prompts")):
                self.assertEqual(f[unit]["erase"], first([q for q in all_rows if q[2] <= 0], index))
                self.assertEqual(f[unit]["reverse"], first([q for q in all_rows if q[2] < 0], index))
            a = z[case]["auc_sky_minus_prm"]
            self.assertEqual(a["exact_gap"], str(auc_gap) if auc_gap is not None else None)
            for rule in audit.RULES:
                valid = [q for q in all_rows if rule == "dynamic"
                         or (rule == "same_mixed" and q[-1] == mask)
                         or (rule == "same_counts" and q[-2] == counts)]
                self.assertEqual(a[rule]["mixed_range"],
                                 [fn(sum(q[-1]) for q in valid) for fn in (min, max)])
                self.assertEqual(a[rule]["make_undefined"], first(q for q in valid if q[3] is None))
                defined = [q for q in valid if q[3] is not None]
                bounds = [float(fn(q[3] for q in defined)) if defined else None for fn in (min, max)]
                self.assertEqual(a[rule]["bounds"], bounds)
                self.assertEqual(a[rule]["texts"]["erase"], first(q for q in defined if q[3] <= 0))
                self.assertEqual(a[rule]["texts"]["reverse"], first(q for q in defined if q[3] < 0))
        return z

    def test_exhaustive_edits_on_small_panels(self):
        rng = np.random.default_rng(3918)
        for _ in range(18):
            n, t = 2, 4
            same = np.tile(np.arange(t), (n, 1))
            if rng.integers(2):
                same[0, 3] = 0
            if rng.integers(2):
                same[1, 1] = 0
            y = rng.integers(0, 2, size=(n, t), dtype=np.uint8)
            scores = rng.integers(0, 4, size=(n, t, 2)).astype(float)
            alt = rng.integers(-1, 2, size=(n, t), dtype=np.int8)
            self.crosscheck(np.take_along_axis(y, same, 1),
                            np.take_along_axis(scores, same[..., None], 1), same,
                            np.take_along_axis(alt, same, 1))

    def test_reversal_and_pure_cohort(self):
        # 1st row has a PRM top hit while Sky orders more pass/fail pairs correctly.
        same = np.tile(np.arange(5), (2, 1))
        y = np.array([[1, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=np.uint8)
        s = np.array([[[4, 3], [1, 2], [3, 4], [3, 0], [3, 0]],
                      [[4, 0], [0, 4], [2, 1], [1, 2], [3, 3]]], dtype=float)
        # Eliminating every mixed row is undefined.
        z = self.crosscheck(y, s, same, np.full_like(y, -1, dtype=np.int8))
        self.assertEqual(z["released"]["auc_sky_minus_prm"]["exact_gap"], "1/6")
        self.assertEqual(z["released"]["full_prm_minus_sky"]["exact_gap"], "1/2")
        self.assertEqual(z["released"]["auc_sky_minus_prm"]["dynamic"]["make_undefined"], 2)
        y.fill(0)
        self.crosscheck(y, s, same, np.zeros_like(y))

    def test_exact_ties_duplicates_and_wide_panel(self):
        # A repeated answer carries 2/3 of PRM's top mass in each row.
        n, t = 21, 32
        same = np.tile(np.arange(t), (n, 1))
        same[:, 1] = 0
        scores = np.zeros((n, t, 2))
        scores[:, :3, 0] = 1
        scores[:, -1, 1] = 1
        y = np.zeros((n, t), np.uint8)
        y[:, :2] = 1
        z = audit.analyze(y, scores, same, np.full((n, t), -1, np.int8))
        f = z["released"]["full_prm_minus_sky"]
        self.assertEqual(f["exact_gap"], "2/3")
        self.assertEqual((f["texts"]["erase"], f["texts"]["reverse"]), (14, 15))
        self.assertEqual(f["texts"]["margin_before_erase"], "1/21")
        self.assertEqual(z["texts"], 31*n)

    def test_auc_budget_expansion(self):
        # AUC gap is +1 on every row. Each fixed-count reversal costs two edits.
        n = 21
        y = np.tile(np.array([1, 0], np.uint8), (n, 1))
        s = np.tile(np.array([[0., 1.], [1., 0.]]), (n, 1, 1))
        z = audit.analyze(y, s, np.tile(np.arange(2), (n, 1)), np.full(y.shape, -1))
        a = z["released"]["auc_sky_minus_prm"]
        self.assertEqual(a["dynamic"]["texts"]["erase"], 21)
        self.assertEqual(a["same_counts"]["texts"]["erase"], 22)
        self.assertEqual(a["same_counts"]["texts"]["reverse"], 22)

    def test_authentication_and_parser(self):
        row = dict(id="A", gold="4", kind="math", source="math-test")
        b = dict(row, id="B", gold="x")
        self.assertEqual(audit.matched_items([b, row], ["A", "B"], "math-test"), ["4", "x"])
        for invalid in [[b], [row, b, row], [b, dict(row, source="else")],
                        [b, dict(row, kind="other")]]:
            with self.assertRaises(ValueError):
                audit.matched_items(invalid, ["A", "B"], "math-test")
        alt, supported, _ = audit.regrade.grades([
            ("4", [r"\boxed{4}", "Final answer: 7", "4x"]),
            ("x", ["4", "x", "7"])], comma=False)
        self.assertEqual(alt.tolist(), [[1, 0, -1], [-1]*3])
        self.assertEqual(supported.tolist(), [True, False])
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                audit.audit_h7()

    def test_inconsistent_aliases_rejected(self):
        same = np.array([[0, 0]])
        y = np.array([[0, 0]])
        s = np.zeros((1, 2, 2))
        with self.assertRaises(ValueError):
            audit.analyze(y, s, same, np.array([[1, -1]]))
        s[0, 1, 0] = 1
        with self.assertRaises(ValueError):
            audit.analyze(y, s, same, y)


if __name__ == "__main__":
    unittest.main()
