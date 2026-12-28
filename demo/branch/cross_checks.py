"""Tests of the loss, independent label calculation and paired contrasts."""

from itertools import product
import unittest

import numpy as np
import mechanics as m
import history


class Checks(unittest.TestCase):
    def test_arms(self):
        for winner, choice in product([0, 1, 3, 4], repeat=2):
            good = {0: [1, 2, 9], 1: [1, 2, 5, 9], 3: [1, 1, 4, 9], 4: [1, 7, 9]}
            j, edits = history.variation(good[winner], good, winner, choice)
            self.assertEqual(j, 1)
            old = m.change(good, sorted(good), winner, choice)[1]["Draw"]
            for arm, (input_ids, target) in edits.items():
                self.assertEqual(input_ids, good[winner if arm == "Shared" else choice])
                if arm == "Whole":
                    self.assertIsNone(target)
                elif arm == "Shared":
                    self.assertEqual(target, dict(index=1, tokens=[2, 2, 1, 7]))
                elif old:
                    self.assertEqual(target, (j, good[winner][j], 2))
                else:
                    self.assertIsNone(target)
        for good in ({1: [1, 9], 2: [1, 9]}, {1: [1, 9]}):
            j, edits = history.variation(good[1], good, 1, 1)
            self.assertIsNone(j)
            self.assertTrue(all(e == ([1, 9], None) for e in edits.values()))
        # EOS can be one of several different next tokens.
        good = {1: [7, 9], 2: [7, 5, 9]}
        self.assertEqual(
            history.variation(good[1], good, 1, 2)[1]["Restore"], ([7, 5, 9], (1, 9, 2))
        )

    def test_equal_losses_and_gradients(self):
        import torch

        torch.manual_seed(711)
        ce = torch.nn.functional.cross_entropy
        for change, labels in [
            (None, [3]),
            ((1, 0, 2), [0]),
            ({"index": 1, "tokens": [4, 0, 4, 2]}, [4, 0, 4, 2]),
        ]:
            logits = torch.randn((3, 7), dtype=torch.float64, requires_grad=True)
            t = torch.tensor([3, 3, 1])
            got = m.total_loss(logits, t, change)
            want = sum(
                ce(logits, torch.tensor([3, k, 1]), reduction="sum") for k in labels
            ) / len(labels)
            torch.testing.assert_close(got, want, atol=1e-12, rtol=0)
            torch.testing.assert_close(
                torch.autograd.grad(got, logits)[0],
                torch.autograd.grad(want, logits)[0],
                atol=1e-12,
                rtol=0,
            )

    def test_contrasts(self):
        z = np.zeros((3, 5, 3))
        panels = {
            k: {
                m: z.copy()
                for m in [
                    "pass",
                    "number",
                    "copy",
                    "missing",
                    "length",
                    "capped",
                    "winner_copy",
                    "any_copy",
                ]
            }
            for k in ["Logged", "Draw", *history.EXTRA]
        }
        panels["Logged"]["pass"][:, :, 0] = 1
        panels["Restore"]["pass"][:, :2, 0] = 1
        panels["Whole"]["pass"][:, :, 1] = 1
        panels["Shared"]["pass"][:, :1, 0] = 1
        a = m.panel(panels, np.ones(5, bool), "pass", iterations=251)
        b = a["history"]
        for k, v in [
            ("Restore_Whole", 140),
            ("interaction", -40),
            ("Logged_Whole", 200),
            ("Logged_Restore", 60),
            ("Draw_Whole", 100),
            ("Shared_Logged", -80),
        ]:
            self.assertAlmostEqual(b[k]["gap"]["estimate"], v)
        self.assertAlmostEqual(b["Shared_Whole"]["absolute"]["estimate"], -80)
        self.assertAlmostEqual(b["Shared_Whole"]["gap"]["estimate"], 120)
        self.assertAlmostEqual(
            b["interaction"]["gap"]["estimate"],
            a["contrasts"]["Logged_Draw"]["gap"]["estimate"]
            - b["Restore_Whole"]["gap"]["estimate"],
        )
        self.assertEqual(
            a["statistics"],
            m.panel(panels, np.ones(5, bool), "pass", 251)["statistics"],
        )


if __name__ == "__main__":
    unittest.main()
