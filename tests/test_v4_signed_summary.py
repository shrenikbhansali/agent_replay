"""A relative negative change does not establish absolute opposition."""

import unittest
from v4 import signed_summary as s


class TestSummary(unittest.TestCase):
    def test_threshold(self):
        self.assertFalse(s.signed([-4, 0], -1))
        self.assertFalse(s.signed([-1, 1], 1))
        self.assertTrue(s.signed([-4, -2], -1))

    def test_condition(self):
        pred = dict(by_seed_prediction_pp=[-6.0] * 5 + [-3.0] * 15)
        c = dict(
            bad_wrong=-3,
            bad_correct=4,
            bad_valid=0,
            good_valid=0,
            no_valid=0,
            no_correct=0,
        )

        def row(v):
            return dict(
                pp=v, adjusted=[v - 2, v + 2], by_seed=[v] * 5, family=4, components=c
            )

        cell = dict(
            logged=row(-5),
            logged_matched=row(-5),
            residual=dict(**row(-1), both90=[-3, 1]),
            rate=row(-4),
            absolute=row(12),
            upgrade=row(-1),
        )
        out = s.summarize(cell, pred, 5, -1)
        self.assertTrue(
            out["sign"] and out["residual_equivalent"] and out["misleading_direction"]
        )
        self.assertEqual(out["keep_absolute"], 12)
        self.assertEqual(out["observed_minus_forecast"], 1)
        self.assertEqual(out["shifted_interval"], [-1, 3])
        self.assertFalse(out["substitution"]["material_sign"])
        cell["residual"]["both90"] = [-4, 1]
        self.assertFalse(s.summarize(cell, pred, 5, -1)["residual_equivalent"])
        cell["logged_matched"]["by_seed"][2] = 0
        with self.assertRaises(AssertionError):
            s.summarize(cell, pred, 5, -1)


if __name__ == "__main__":
    unittest.main()
