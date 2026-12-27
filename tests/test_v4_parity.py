"""Direction, units, seed pairing and reversal tests for the SQL decisions."""

from types import SimpleNamespace
import unittest
import numpy as np
from v4.report_parity import analyze, intstats, setups, allocation_predictions
from v4.parity import LEFT, RIGHT, plan
from v4.small_audit import METRICS, run, design, regret


def fixture(task):
    # Old solvers get opposite halves right, new solver gains or loses
    # exactly 25 points. A chooses first in Markdown / BIRD, B reciprocates.
    base = np.tile([1, 0, 0, 1], 40)
    new = np.tile([1, 1, 0, 1], 40)
    low = np.tile([0, 0, 0, 1], 40)
    grades = {
        RIGHT: 1 - base,
        "phi14": base,
        "gemma412": new if task == "bird" else base,
        "o37": low,
        "q314": new,
    }
    return SimpleNamespace(
        cluster=np.repeat(np.arange(8), 20),
        rows=list(range(len(base))),
        ok=grades,
        signal={k: np.ones_like(base) for k in grades},
    )


def cases(mode, task):
    layout = setups(mode, task)
    banks = {t: fixture(t) for t, *_ in layout}
    data = {}
    for pol, name in enumerate(("A", "B")):
        values = {}
        for k, (t, c, *_) in enumerate(layout):
            for m in LEFT:
                for slot in (0, 1):
                    picks = np.full(160, int(slot == k ^ pol))
                    values[t, c, m, slot] = (picks, picks * 0.8 + 0.1)
        data[name, 12] = values
        data[name, 13] = values
    return data, banks, layout


class ParityTests(unittest.TestCase):
    def test_mirrored_change(self):
        for mode, t in [("format", "bird"), ("format", "spider"), ("joint", "both")]:
            res = analyze(*cases(mode, t), ("A", "B"), (12, 13), draws=64, small=False)
            s = res["metrics"]
            for key in ("old_mean", "old_first", "old_second", "old_choose_first"):
                self.assertAlmostEqual(s["A-B"]["mean_" + key]["point"], 0)
            for key, sign in [("first", 1), ("second", -1)]:
                d = "allocation_delta_" + key
                self.assertAlmostEqual(s["A"][d]["point"], 12.5 * sign)
                self.assertAlmostEqual(s["B"][d]["point"], -12.5 * sign)
                self.assertAlmostEqual(s["A-B"][d]["point"], 25 * sign)
                self.assertEqual(s["A-B"][d]["valid_draws"], 64)
            self.assertTrue(all(res["old_equivalence"].values()))
            pk = res["estimates"]["A_12"]
            for m in ("frequency", "conditional", "retained", "observed"):
                np.testing.assert_allclose(pk["decision_pp"][m], [12.5, -12.5])
            if mode == "format":
                self.assertEqual(pk["regret_pp"]["old_signed"], [6.25, 6.25])
                self.assertAlmostEqual(s["A-B"]["0_old_choose_first"]["point"], 100)
            np.testing.assert_allclose(s["A"]["allocation_delta_mean"]["ci99375"], [0, 0])

    def test_loco_keeps_request_weights_and_mask(self):
        data = np.array([[0, 1, 0, 1, 1, 1], [1, 1, 0, 0, 0, 0]])
        ids = np.array([0, 0, 1, 1, 1, 2])
        mask = np.array([1, 1, 1, 0, 1, 1])
        full, draws, leave = intstats(
            data, (ids, mask), np.array([[1, 1, 1], [0, 1, 2]]), np.array([[0.5, 0.5], [1, 0]])
        )
        np.testing.assert_allclose(full, [60, 40])
        np.testing.assert_allclose(draws, [50, 75])
        for j in range(3):
            self.assertAlmostEqual(leave[j], data[:, (ids != j) & (mask > 0)].mean() * 100)

    def test_mixed_shortcut(self):
        for s in (141101, 141102, 141103):
            ix, bits = plan(s)
            self.assertEqual(len(set(ix)), 200)
            self.assertEqual(bits.count(1), 56)

    def test_downgrade_does_not_reward_cutting_high_use(self):
        left = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]])
        right = np.zeros_like(left)
        table = dict(zip(METRICS, run(left, right, (None, None), (0.3, 0.3), -1)))
        self.assertEqual(table["coin"], 25)
        self.assertEqual(table["two"], 50)
        for m in ("old_picks", "new_picks", "weighted", "paired", "new_with_log"):
            self.assertEqual(table[m], 0)

    def test_small_trial_uses_complement(self):
        left = np.array([[0, 1, 1], [1, 0, 0], [1, 1, 1], [1, 1, 1]])
        right = np.zeros_like(left)
        idx = np.array([[0]])
        out = dict(zip(METRICS, run(left, right, (idx, idx), (1, 1))))
        self.assertEqual(out["paired"], 50)
        self.assertEqual(out["coin"], 25)
        self.assertEqual(out["two"], 0)
        rng = design(25, 9, 50, (1, 2, 4, 8, 16))
        self.assertEqual(rng.shape, (50, 16))
        self.assertTrue(all(len(set(row)) == 16 for row in rng))
        np.testing.assert_allclose(
            regret(np.array([-2.0, 1.0, 3.0]), np.array([1, 1, 0.0])), [2.0, 0.0, 1.5]
        )

    def test_rank_reverses_only_the_accuracy_rule(self):
        a = dict(observed=np.array([0.10, -0.10]), old=np.array([0.2, 0.6]))
        b = dict(observed=np.zeros(2), old=np.array([0.6, 0.2]))
        for rank, expected in [(1, [5.0, 5.0]), (-1, [0.0, 0.0]), (0, [2.5, 2.5])]:
            p = allocation_predictions(a, b, True, rank)
            np.testing.assert_allclose(p["regret_pp"]["old_signed"], expected)
            np.testing.assert_allclose(p["regret_pp"]["old"], [5.0, 5.0])


if __name__ == "__main__":
    unittest.main()
