import unittest
import numpy as np
from tiebench import sha256_file
from v4 import report_uf as u, uf_score as f


class External(unittest.TestCase):
    def test_immutable(self):
        self.assertEqual(sha256_file(f.e.LOCK), f.LOCKED)
        pairs = [([2] * i, [2]) for i in range(1, 2632)]
        groups = list(f.partition("arena", pairs))
        self.assertEqual(sum(groups, []), list(range(len(pairs))))
        self.assertEqual(list(map(len, groups)), [960, 960, 711])
        self.assertEqual(list(map(len, f.partition("anchor", pairs[:540]))), [270, 270])

    def test_pair_score(self):
        refs = np.array([-1, -2, -4, -7])
        raw = np.array([[-1.5, -3, -3, -3]])
        ids = np.array([[0, 1], [1, 0], [0, 0], [2, 3]])
        score = u.response_values(raw, refs, np.array([1, 1, 1, 10]), np.array([0, 1, 1, 1]), ids)
        np.testing.assert_array_equal(score["reward"][0], [100, 100, 50, 100])
        np.testing.assert_array_equal(score["norm"][0], [100, 100, 50, 0])
        np.testing.assert_array_equal(score["raw"][0], [100, 100, 50, 50])
        np.testing.assert_array_equal(score["numeric_tie"][0], [0, 0, 100, 0])

    def test_control_and_orientation(self):
        rows = []
        tags = ["A", "B", "C"]
        exposure = {"A": 0.8, "B": 0, "C": -0.8}
        for i in range(5):
            x, y, z = f.e.prepare([(f"q{i}", ["a", "b", "c"], tags, -1, False)], exposure, set(), set())
            for r in y:
                r["which"] = [i * 3 + j for j in r["which"]]
                rows.append(r)
        strength = np.tile([-2, -3, -4], (3, 5)).astype(float)
        base = np.full(15, -3.0)
        rec = u.analyze(
            "alpaca",
            rows,
            exposure,
            base,
            np.ones(15),
            np.zeros(15, bool),
            dict(released=strength, reversed=-strength - 6, random=strength, tie_aware=strength),
            100,
        )
        self.assertEqual(rec["differences"]["higher_all"]["groups"], 5)
        self.assertTrue(rec["decision"]["positive"])
        self.assertEqual(rec["summary"]["rankings"]["released"], tags)
        self.assertEqual(rec["summary"]["rankings"]["reversed"], tags[::-1])
        self.assertEqual(rec["summary"]["omitting"]["C"], 100)
        self.assertEqual(rec["summary"]["source_pairs"]["A/B"]["high_wins_change"], 100)
        self.assertEqual(rec["differences"]["released_minus_random"]["point"], 0)
        for i, r in enumerate(rows):
            r["vote"] = i % 3
        rec = u.analyze(
            "arena",
            rows,
            exposure,
            base,
            np.ones(15),
            np.zeros(15, bool),
            dict(released=strength, reversed=-strength - 6),
            100,
        )
        for key, expected in zip(("strict", "user_high", "user_low"), (0, 100, -100)):
            self.assertEqual(rec["differences"]["human_" + key]["point"], expected)
        self.assertEqual(rec["differences"]["higher_human_tie"]["n"], 5)

    def test_cluster_means(self):
        values = np.array([[-50, 50, 25]])
        mask = np.ones(3, bool)
        rec = u.prompt_bootstrap(np.array(["a", "a", "b"]), {"out": (values, mask)}, 500)
        self.assertEqual(rec["out"]["ci95"], [0, 25])
        self.assertEqual(rec["out"]["groups"], 2)
        self.assertAlmostEqual(rec["out"]["point"], 25 / 3)
