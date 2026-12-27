"""Test the allocation decision on synthetic panels with exact expected answers."""

import unittest
import numpy as np
from types import SimpleNamespace
from v4.allocation_eval import choices, metrics, conditional_masks, paired_estimates, bootstrap_blocks
from v4.report_allocation import decision
from v4.crosswork import recipes, ORIG, FIXED, MAIN, TASKS


class AllocationTests(unittest.TestCase):
    def setup_bank(self):
        # Five independent pairs of queries. The incumbent and partner each
        # win five. The proposed model improves by four without losing any.
        x = np.array([0, 1] * 5)
        y = 1 - x
        z = x.copy()
        z[:8] = 1
        p = SimpleNamespace(
            ok={ORIG: x, FIXED: y, MAIN: z},
            hashes={},
            rows=[dict(id=i) for i in range(10)],
            signal={k: np.ones_like(x) for k in (ORIG, FIXED, MAIN)},
            cluster=np.repeat(np.arange(5), 2),
        )
        return p

    def outputs(self, p, idx):
        a = {}
        for m in (ORIG, MAIN):
            for slot in range(2):
                entries = []
                names = [FIXED] * 2
                names[slot] = m
                for i in range(10):
                    entries.append(
                        dict(
                            id=str(i),
                            k=2,
                            passed=[s for s, m1 in enumerate(names) if p.ok[m1][i]],
                            correct=int(p.ok[names[idx]][i]),
                            probs=[0.9, 0.1][:: 1 if idx == 0 else -1],
                            pick=idx,
                        )
                    )
                a[m, slot] = choices(entries, p, m, slot)
        return a

    def test_two_readers(self):
        p = self.setup_bank()
        banks = {t: p for t in TASKS}
        choices_by_task = {}
        raw = {}
        masks = {}
        scores = {}
        for j, t in enumerate(TASKS):
            d, r, c = metrics(p, self.outputs(p, j), MAIN)
            raw[t] = r
            choices_by_task[t] = c
            masks[t] = conditional_masks(p.ok[ORIG], p.ok[FIXED], p.ok[MAIN], d)
            scores[t] = {("A", k): np.array([v, v]) for k, v in d.items()}
        f = recipes(banks, raw, choices_by_task, MAIN)
        np.testing.assert_allclose(f["bird"]["conditional"], [40, 0])
        np.testing.assert_allclose(f["lcb"]["conditional"], [0, 40])
        np.testing.assert_allclose(f["bird"]["pooled"], [20, 20])
        est = paired_estimates(scores, banks, masks, [1, 2], draws=100)
        z = est["overall"]["A"]
        self.assertAlmostEqual(z["old_random"]["point"], 50)
        self.assertAlmostEqual(z["old_conflict_gap"]["point"], 0)
        self.assertAlmostEqual(z["decision_first"]["point"], 20)
        self.assertAlmostEqual(z["decision_second"]["point"], -20)
        self.assertAlmostEqual(z["decision_random"]["point"], 0)
        self.assertAlmostEqual(z["decision_switch0"]["point"], 0)
        self.assertAlmostEqual(z["decision_inherit0"]["point"], 20)

    def test_group_order(self):
        p = self.setup_bank()
        rng = np.random.default_rng(555)
        for groups in (
            np.arange(10),
            np.array([f"{n:02d}" for n in reversed(range(10))]),
            rng.permutation(10),
            p.cluster,
        ):
            p.cluster = groups
            v = np.stack([np.arange(10), np.arange(10) + 2])
            mask = np.arange(10) != 2
            result = bootstrap_blocks({("A", "x"): v}, {"x": mask}, p, rng, np.full((100, 2), 0.5))
            point, _, omit = result["A", "x"]
            np.testing.assert_allclose(point, 100 * v[:, mask].mean(-1))
            np.testing.assert_allclose(
                omit, [100 * v[:, mask & (groups != g)].mean() for g in np.unique(groups)]
            )

    def test_decision_cost(self):
        truth = np.array([[5, 3], [-1, 7]])
        out = decision(truth[::-1], truth)
        self.assertEqual(out["first"]["regret"], 3)
        self.assertEqual(out["second"]["regret"], 2)
        self.assertEqual(out["random"]["regret"], 0.5)
        self.assertEqual(decision(-truth * 0 - 5, truth)["first"]["regret"], 2.5)
        self.assertEqual(decision(truth, truth)["random"]["regret"], 0)


if __name__ == "__main__":
    unittest.main()
