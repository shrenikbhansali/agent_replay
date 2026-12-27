import unittest

import numpy as np

from v4 import transplant as t


class Transfer(unittest.TestCase):
    def test_rank_against_direct_enumeration(self):
        rng = np.random.default_rng(14)
        for i in range(12):
            n, g = 45, 8
            pair = rng.integers(3, size=n)
            groups = rng.integers(g, size=n)
            f = rng.integers(4, size=(n, 5)) - 2
            shifts = rng.integers(-1, 2, size=n)
            clusters = rng.multinomial(g, [1 / g] * g, size=10)
            clusters[0] = 1
            record = t.prepare(pair, groups, f, shifts)
            truth = np.zeros((len(clusters), 6))
            for a in np.flatnonzero(shifts > 0):
                for b in np.flatnonzero(shifts < 0):
                    if pair[a] == pair[b] and groups[a] != groups[b]:
                        w = clusters[:, groups[a]] * clusters[:, groups[b]]
                        truth[:, 0] += w
                        truth[:, 1:] += w[:, None] * (1 + np.sign(f[a] - f[b])) / 2
            np.testing.assert_array_equal(t.raw(record, clusters), truth)

    def test_mirror_and_duplicate_prompt(self):
        pair = np.array([[1, 2], [2, 1], [1, 2], [2, 1], [1, 2], [1, 2], [3, 4]])
        groups = np.array(list("abbcdde"))
        f = np.array([3.0, -3.0, 3.0, 4.0, -3.0, 0.0, -1.0])[:, None] * np.array(
            [1, 0, 2, -1, 1]
        )
        q = np.array([[1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 1.0]])
        target = {"released": q, "reversed": -q}
        x = t.rank_study(pair, groups, f, target, 128)
        a = x["seeds"][0]
        self.assertEqual(
            (a["matches"], a["switches"], a["supporting"], a["pairs"]), (6, 6, 5, 1)
        )
        self.assertEqual(
            x["scores"],
            dict(
                donor=100,
                random=50,
                length=100,
                log_length=0,
                lexical=100,
                short=0,
                log_short=100,
            ),
        )
        self.assertEqual(x["advantages"]["best"]["point"], 0)
        mirrored = t.rank_study(
            pair[:, ::-1], groups, -f, {k: -w for k, w in target.items()}, 128
        )
        self.assertEqual(x, mirrored)

    def test_no_match(self):
        pairs = np.array([[1, 2], [2, 1]])
        f = np.zeros((2, 5))
        for y, g in [([0, 0], ["a", "b"]), ([1, 1], ["a", "a"]), ([-1, 1], ["a", "b"])]:
            p = np.array([y])
            x = t.rank_study(pairs, np.array(g), f, {"released": p, "reversed": -p}, 40)
            self.assertFalse(x["eligible"])
            self.assertIsNone(x["seeds"][0]["concordance"]["donor"])

    def test_neutral_estimation(self):
        rng = np.random.default_rng(11)
        g = np.arange(12)
        pairs = np.tile([1, 2], (len(g), 1))
        f = rng.normal(size=(len(g), 5))
        neutral = rng.normal(size=(3, len(g)))
        raw = dict(
            released=neutral + f[:, 0] / 2,
            reversed=neutral - f[:, 0] / 2,
            tie_aware=neutral,
        )
        out = t.corrections(pairs, g, f, raw, np.zeros(len(g)), np.ones(len(g)), 80)
        self.assertEqual(out["released"]["donor"]["disagree"]["point"], 0)
        self.assertTrue(out["passes"]["distance"])
        self.assertAlmostEqual(out["reversed"]["donor"]["distance"]["point"], 0)
        self.assertAlmostEqual(
            out["released"]["donor"]["agreement"]["point"],
            out["equal_agreement"]["point"],
        )
        b = t.similarity(pairs, raw, f, np.tile(f[:, [0]], (1, 3)))
        for r in b.values():
            np.testing.assert_allclose(r["donor"], 1)
            np.testing.assert_allclose(r["donor_holdout"], 1)


if __name__ == "__main__":
    unittest.main()
