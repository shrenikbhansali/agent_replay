"""Trial assignment, leakage, proposal cost, and one-rotation deployment tests."""

from dataclasses import replace
import unittest
import numpy as np

from v4.reliability import Slate
from v4.target_trial import (
    choose,
    calibrated,
    fixed_menu,
    experiment,
    splits,
    priority,
    replay_one,
)


def sample(n=48, seed=3):
    rng = np.random.default_rng(seed)
    valid = rng.binomial(1, 0.75, (n, 4))
    grades = rng.binomial(1, 0.6, (n, 4)) * valid
    rot = rng.integers(4, size=n)
    panel = {}
    for m in ["gr8", "ms24"]:
        field = rng.uniform(0.01, 1.0, (4, n, 4))
        field /= field.sum(-1, keepdims=True)
        grades = grades.copy()
        grades[:, 0] = rng.binomial(1, 0.7, n) * valid[:, 0]
        panel[m] = Slate((m, "q", "p", "o"), field, valid, grades, rot)
    return panel


class TestTrial(unittest.TestCase):
    def test_assignments(self):
        group = np.arange(96) // 8
        for grouped in (True, False):
            old, evaluated = [], []
            for rep, b, cal, test in splits(group, grouped, (7, 15, 35), 10):
                self.assertEqual(len(set(cal)), b)
                self.assertFalse(set(cal) & set(test))
                if b != 7:
                    self.assertTrue(set(old) < set(cal))
                    self.assertTrue(set(test) <= set(evaluated))
                old, evaluated = cal, test
                if grouped:
                    self.assertFalse(set(group[test]) & set(group[cal]))
                    self.assertEqual(len(test), 96 - 8 * ((b + 7) // 8))
                else:
                    self.assertEqual(len(test), 96 - b)

    def test_menu_calls(self):
        a, b = sample(seed=0), sample(seed=1)
        s = b["ms24"]
        perm = [3, 0, 1, 2]
        y, calls = priority(s, perm)
        for i, row in enumerate(s.feasible):
            k = next((j for j, m in enumerate(perm) if row[m]), None)
            self.assertEqual(calls[i], 4 if k is None else k + 1)
            self.assertEqual(y[i], 0 if k is None else s.passed[i, perm[k]])
        ready = fixed_menu(a["ms24"], a["gr8"], s, {})
        menu, choices = ready
        self.assertEqual(len(choices["orders"]), 28)
        cal = np.arange(16)
        test = np.arange(16, 48)
        out, dec = replay_one(ready, b["gr8"], s, cal, test)
        for key, alternatives in choices.items():
            self.assertEqual(dec[key], choose(menu, alternatives, cal))
            self.assertGreaterEqual(out["try_" + key]["regret"], 0)
        self.assertEqual(out["raw"]["calls"], 4)
        self.assertEqual(out["raw"]["reads"], 1)
        self.assertEqual(out["target_prior"]["reads"], 0)
        self.assertGreaterEqual(out["try_orders"]["in_menu_max"], out["try_wide"]["in_menu_max"])

    def test_no_outcomes_from_test(self):
        a, b = sample(seed=0), sample(seed=1)
        s = b["ms24"]
        cal, test = np.arange(18), np.arange(18, 48)
        p = s.passed.copy()
        p[test] = 0
        altered = replace(s, passed=p)
        for panel in (s, altered):
            menu, opts = fixed_menu(a["ms24"], a["gr8"], panel, {})
            dec = [choose(menu, v, cal) for v in opts.values()]
            estimates = calibrated(panel, b["gr8"], test, cal)
            if panel is s:
                reference = dec
                costs = [t["calls"] for t in estimates.values()]
            else:
                self.assertEqual(dec, reference)
                self.assertEqual([t["calls"] for t in estimates.values()], costs)
                self.assertEqual(sum(t["score"] for t in estimates.values()), 0)

    def test_all_splits(self):
        panels = [(sample(seed=i), sample(seed=10 + i)) for i in range(2)]
        table = experiment(np.arange(48) // 4, panels, {}, trials=3, sizes=(7, 10))
        self.assertEqual(sorted(table), ["group", "item"])
        for row in table.values():
            for b, block in row.items():
                self.assertEqual(block["target_budget"]["generated"], 5 * b)
                self.assertEqual(block["target_budget"]["reader_calls"], 2 * b)
                self.assertEqual(sum(block["choices"]["gr8_wide"].values()), 6)
                x = block["stats"]
                for m in x["ms24"]:
                    self.assertAlmostEqual(
                        x["ms24"][m]["change_score"]["mean"],
                        x["ms24"][m]["score"]["mean"] - x["gr8"][m]["score"]["mean"],
                    )
                    self.assertAlmostEqual(
                        x["gr8"][m]["vs_try_binary"]["mean"],
                        x["gr8"][m]["score"]["mean"] - x["gr8"]["try_binary"]["score"]["mean"],
                    )


if __name__ == "__main__":
    unittest.main()
