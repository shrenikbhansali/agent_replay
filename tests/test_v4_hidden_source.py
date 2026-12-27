from unittest import TestCase
import numpy as np

from tiebench import sha256_file, load_json
from v4 import hidden_source as s, uf_join as j, uf_external_data as e


class HiddenSource(TestCase):
    def test_ambiguous_pair(self):
        src = dict(early=1, late=-1)
        left = dict(response="1", model="early", overall_score=4)
        right = dict(response="2", model="late", overall_score=2)
        original = dict(prompt="P", score_c=4, score_r=2)
        for dup in (False, True):
            rec = ("raw", [left, right] + ([right] if dup else []))
            z = j.exact(rec, original, ("1", "2"), {"P"}, src)
            self.assertEqual(z["unique"], not dup)
            self.assertTrue(z["found"] and z["train_overlap"])
            self.assertFalse(z["discrepancy"])
            self.assertEqual(z["exposure"], 2)
            self.assertEqual(z["slot"], [0, 1])
        self.assertFalse(j.exact(rec, original, ("1", "1"), set(), src)["found"])

    def test_equal_prior(self):
        # 3 early, 1 late. Equal weighting of strata differs from raw change in accuracy.
        prior = np.array([True, True, True, False])
        values = np.ones((3, 4, 4)) * 10
        values[:, 3, :] = -30
        scores = s.compare(values, np.arange(4), prior, draws=200)
        self.assertEqual(scores["overall"]["reward_win"]["point"], 0)
        self.assertEqual(scores["balanced_early"]["reward_win"]["point"], 20)
        self.assertAlmostEqual(scores["better_last"]["reward_win"]["ci975"][0], -30)

    def test_audited_counts(self):
        report = load_json(s.DEST)
        self.assertEqual(report["alignment"], sha256_file(j.CARD))
        self.assertEqual(report["prior"], sha256_file(s.PRIOR))
        self.assertEqual(report["plan"], sha256_file(j.PLAN))
        sub = report["records"]["strict"]["unique"]
        self.assertEqual(sub["n_early"] + sub["n_late"], 1687)
        self.assertTrue(all(report["tests"].values()))
        sums = []
        for order, key in [("early", "better_first"), ("late", "better_last")]:
            flip = sub["flips"][order]
            self.assertFalse(any(flip["half"]))
            n = sub["n_" + order]
            diffs = (np.array(flip["to_correct"]) - np.array(flip["to_incorrect"])) * 100 / n
            np.testing.assert_allclose(sub["effect"][key]["reward_win"]["per_seed"], diffs)
            sums.append(diffs)
        np.testing.assert_allclose(
            sub["effect"]["balanced_early"]["reward_win"]["per_seed"], (sums[0] - sums[1]) / 2
        )
        self.assertNotEqual(sub["accuracy"]["released"], sub["accuracy"]["reversed"])

    def test_external_separation(self):
        e.verify_plan()
        card = load_json(e.LOCK)
        self.assertEqual(sha256_file(e.__file__), card["data"])
        self.assertEqual(card["panels"]["arena"]["units"], 5800)
        self.assertEqual(card["panels"]["alpaca"]["units"], 796)
        ranks = j.exposure()
        names = [e.source(k) for k in e.INTAKE]
        self.assertEqual(len(set(names)), 11)
        self.assertTrue(set(names).issubset(ranks))
        self.assertEqual(e.source("gpt-4-1106-preview"), "gpt-4")
        self.assertEqual(e.source("gpt-4o-mini"), "gpt-4o-mini")
        rows = [("q", ["x", "y", "x"], ["alpaca-7b", "vicuna-33b", "gpt-4"], -1, False)]
        docs, items, groups = e.prepare(rows, ranks, set(), set())
        self.assertEqual(len(docs), 2)
        self.assertEqual(len(items), 3)
        self.assertEqual(len(groups), 1)
        self.assertTrue(all(set(d) == {"q", "a"} for d in docs))
        self.assertEqual(items[0]["high"], 0)
        self.assertEqual(items[1]["which"], [0, 0])
        self.assertEqual(items[2]["high"], 1)
