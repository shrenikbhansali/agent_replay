"""Tests of random-sign histories and paired seed inference."""

import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
from v4 import rewrites_fit as f, rewrite_stats as st, report_rewrites as report
from tiebench import load_json


class Changes(unittest.TestCase):
    def setUp(self):
        self.n = 16384
        self.steps = [[[32 * b + i for i in range(32)]] for b in range(512)]
        self.mask = np.arange(self.n) < 1942
        self.z = f.signs(self.mask, 143101)

    def test_frozen_and_zero(self):
        self.assertTrue((self.z["E"] == ~self.mask).all())
        self.assertNotEqual(f.h4.sha_array(self.z["A"]), f.h4.sha_array(self.z["B"]))
        proof = f.check_schedule(self.steps, self.z)
        self.assertEqual(proof["visits"], self.n)
        self.assertIn("common", proof["matches"])
        bad = self.steps[:-1] + self.steps[0:1]
        with self.assertRaises(AssertionError):
            f.check_schedule(bad, self.z)
        with self.assertRaises(AssertionError):
            f.signs(np.array([True, False]), 143101)
        tab = load_json(f.OUT / "assignments.json")
        for seed in f.SEEDS["hs"]:
            mask = np.arange(8119) < 7164
            self.assertEqual(
                f.verify_design(mask, f.signs(mask, seed)), tab["arms"]["hs"][str(seed)]
            )

    def test_subsets(self):
        changed = self.z["A"] != self.z["B"]
        clip = np.arange(self.n) % 3 == 0
        m = st.masks(self.mask, self.z, clip, self.steps)
        self.assertTrue(np.array_equal(m["changed"] | m["stable"], self.mask))
        self.assertEqual(int(m["complete"].sum()), int((changed & ~clip).sum()))
        self.assertEqual(int(m["quarter1"].sum()), changed.sum())
        self.assertEqual(m["visits2"].sum(), 0)

    def test_compact(self):
        test = dict(
            q=np.ones(4, int), tokens=np.arange(18), offset=np.array([0, 3, 8, 12, 18])
        )
        out = f.compact(test, np.array([0, 2]))
        self.assertEqual(out["tokens"].tolist(), [0, 1, 2, 8, 9, 10, 11])
        self.assertEqual(out["offset"].tolist(), [0, 3, 7])

    def test_questions(self):
        values = np.ones((3, 100))
        keep = np.ones_like(values, bool)
        keep[0, 20:65] = False
        self.assertEqual(st.report(values, keep, np.arange(100), 600)["ci95"], [1, 1])
        x = np.array([[0.0, 0, 1.0], [0.0, 0.0, 0.0]])
        good = np.array([[True, True, True], [True, True, False]])
        r = st.report(x, good, np.array([1, 1, 2]))
        self.assertEqual(r["per_seed"], [0.5, 0.0])
        self.assertEqual(r["prompts"], [2, 1])

    def test_scoring(self):
        pairs = np.arange(2 * self.n).reshape(-1, 2)
        values = np.arange(self.n * 2, dtype=float)
        a, b = values.copy(), values.copy()
        a[::2] += self.z["A"]
        b[::2] += self.z["B"]
        length = 2 * np.ones(len(a))
        flip = self.z["A"] != self.z["B"]
        res = st.measures(self.mask, self.z, a, b, values, pairs, length)
        self.assertTrue(np.all(res["direction"][flip] == 1))
        self.assertTrue(np.all(res["direction"][~flip] == 0.5))
        self.assertTrue(np.all(res["both"] == 1))
        self.assertTrue(np.all(res["disagreement"] == flip))
        negative = st.measures(self.mask, self.z, b, a, values, pairs, length)
        self.assertTrue(np.all(negative["direction"][flip] == 0))

    def test_report(self):
        n = 400
        pairs = np.arange(n * 2).reshape(n, 2)
        mask = np.arange(n) < 200
        ctx = dict(
            data={
                "q": np.ones(n * 2 + 20, int),
                "clip": np.zeros(n * 2 + 20, bool),
                "offset": np.arange(n * 2 + 21) * 2,
            },
            pairs=pairs,
            test=np.arange(n * 2, n * 2 + 20).reshape(-1, 2),
            train_groups=np.arange(n),
            valid_groups=np.arange(10),
            mask=mask,
            pack="synthetic",
            manifest="source",
            ref=np.ones(n * 2 + 20) * -2,
        )

        def plan(_, seed):
            z = f.signs(mask, seed)
            steps = [[[i]] for i in range(n)]
            return dict(steps=steps, signs=z, proof={}, design={})

        def verify(_, p, k):
            y = ctx["ref"].copy()
            arm = k.rstrip("E")[-1]
            y[pairs[:, 0]] += p["signs"][arm] * (0.1 if k.endswith("E") else 1.0)
            return y, dict(initial=k[:-1], final=k)

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "r.json"
            with patch.object(f, "inputs", return_value=ctx), patch.object(
                f, "plan", side_effect=plan
            ), patch.object(f, "verify", side_effect=verify), patch.object(
                report, "path", return_value=dst
            ), patch.object(report, "DRAWS", 100):
                report.report("o37", "hs", "common", 3)
                report.report("o37", "hs", "common", 3, check=True)
                row = load_json(dst)
                self.assertTrue(row["passes"])
                self.assertAlmostEqual(row["current"]["total"]["detection"]["mean"], 1)
                self.assertAlmostEqual(
                    row["change"]["last"]["magnitude"]["mean"], -1.8, places=5
                )
                self.assertEqual(row["heldout"]["total"]["mean"]["mean"], 0.5)
