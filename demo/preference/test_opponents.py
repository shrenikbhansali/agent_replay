import itertools
import math
import random
import unittest

import opponents as op


class TestMatching(unittest.TestCase):
    def test_scores(self):
        for s in itertools.product(range(6), repeat=4):
            m, n = op.outcomes(s)
            self.assertLessEqual(abs(m - n), 2)
            self.assertEqual(m + n, sum(op.win(a, b) for a in s[:2] for b in s[2:]))
        self.assertEqual(op.outcomes((4, 3, 2, 1)), (4, 4))
        self.assertEqual(op.outcomes((2, 2, 2, 2)), (2, 2))
        self.assertEqual(op.outcomes((4, 2, 3, 1)), (4, 2))

    def test_exact_for_random_bank(self):
        rng = random.Random(4930)
        trial = lambda: op.Trial(
            op.outcomes(rng.choices(range(9), k=4)),
            op.outcomes(rng.choices(range(9), k=4)),
            bool(rng.randrange(2)),
            True,
        )
        for n in range(1, 11):
            many = [trial() for _ in range(n)]
            estimate = op.analyze(many)
            rows = [op.score(many, p) for p in itertools.product((0, 1), repeat=n)]
            gaps = [z["gap"] for z in rows]
            fixed = [z["gap"] for z in rows if z["M"] == n // 2]
            v = estimate["fixed"]
            self.assertAlmostEqual(min(gaps), v["minimum"]["gap"])
            self.assertAlmostEqual(max(gaps), v["maximum"]["gap"])
            self.assertAlmostEqual(min(fixed), v["quota_min"]["gap"])
            self.assertAlmostEqual(max(fixed), v["quota_max"]["gap"])
            dist = estimate["fair"]
            mean = sum(gaps) / len(gaps)
            sd = math.sqrt(sum((x - mean) ** 2 for x in gaps) / len(gaps))
            self.assertAlmostEqual(dist["mean"], mean)
            self.assertAlmostEqual(dist["sd"], sd)
            self.assertAlmostEqual(
                dist["first_ahead"], sum(x > 0 for x in gaps) / len(gaps)
            )
            self.assertAlmostEqual(dist["tied"], sum(x == 0 for x in gaps) / len(gaps))

    def test_same_grades(self):
        v = op.evaluate(op.demo())["panels"]["fixed_grades"]
        self.assertTrue(v["quota_possible"])
        self.assertEqual(v["fixed"]["maximum"]["gap"], 50.0)
        self.assertEqual(v["fixed"]["minimum"]["gap"], -50.0)
        self.assertEqual(v["fair"]["tied"], 0.5)

    def test_input_checks(self):
        a = op.demo()[0]
        self.assertIsNone(op.prepare(dict(a, grades=[4, 2, 2, 1])))
        with self.assertRaises(ValueError):
            op.prepare(dict(a, first=[0, 0, 0, float("nan")]))
        with self.assertRaises(ValueError):
            op.prepare(dict(a, second=[0, 0]))
        with self.assertRaises(ValueError):
            op.prepare(dict(a, text="skip"))
        with self.assertRaises(ValueError):
            op.prepare(dict(a, lengths=[3, 2, 1, False]))
        with self.assertRaises(ValueError):
            op.evaluate([])
        with self.assertRaises(ValueError):
            op.score([op.prepare(a)], [0, 1])

    def test_length_matching(self):
        a = op.demo()[0]
        self.assertTrue(op.prepare(a).length_match)
        self.assertFalse(op.prepare(dict(a, lengths=[3, 7, 8, 5])).length_match)


if __name__ == "__main__":
    unittest.main()
