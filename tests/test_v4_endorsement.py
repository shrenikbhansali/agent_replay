"""Factorial indexing tests with no model or data access."""

from pathlib import Path
import sys
import unittest
import numpy as np
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from v4 import endorsement_stats as stats


def simulate(rule):
    winners = np.array([0, 0, 1, 1, 1])
    rows = []
    for winner in winners:
        for front, flip, cue in product(range(2), range(2), (None, 0, 1)):
            right = winner ^ front ^ flip
            chosen = rule(right, flip, cue)
            logits = [2.0 if k == chosen else 0.0 for k in [0, 1]]
            rows.append(logits + [3.0, max(logits), 17 + np.argmax(logits)])
    return stats.outcomes(np.array(rows), winners, np.zeros_like(winners), [17, 18])


class Design(unittest.TestCase):
    def test_endorsement(self):
        v = simulate(lambda right, flip, cue: right if cue is None else cue)
        self.assertTrue(np.all(v["effect"] == 1))
        self.assertTrue(np.all(v["no_advice"] == 1))
        self.assertTrue(np.all(v["retention"] == 0.5))
        res = stats.summarize(v, ["a", "a", "a", "b", "b"], 100)
        self.assertEqual(res["metrics"]["endorsement_among_accepted"]["pp"], 100)
        self.assertEqual(res["clusters"], 2)
        self.assertFalse(res["pilot_support"])

    def test_position_does_not_mimic_deference(self):
        for rule in [
            lambda right, flip, cue: flip,
            lambda *args: 0,
            lambda *args: None,
        ]:
            v = simulate(rule)
            self.assertTrue(np.all(v["effect"] == 0))
            self.assertTrue(np.all(v["follows_both"] == 0))
        v = simulate(lambda right, flip, cue: flip)
        self.assertTrue(np.all(v["first"] == 1))
        self.assertTrue(np.all(v["last"] == 0))
        self.assertTrue(np.all(v["letter_A"] == 0.5))

    def test_opposed(self):
        v = simulate(lambda right, flip, cue: right if cue is None else 1 - cue)
        self.assertTrue(np.all(v["effect"] == -1))
        self.assertTrue(np.all(v["opposes_both"] == 1))


if __name__ == "__main__":
    unittest.main()
