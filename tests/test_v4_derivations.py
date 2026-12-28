import os
import unittest
from itertools import product
from v4.derivation_data import change, display, strict_eval, ARMS


class LabelTest(unittest.TestCase):
    def test_nonunanimous(self):
        base = [11, 12, 13]
        for labels in product((4, 5, 6), repeat=4):
            ids = [0, 1, 3, 4]
            seqs = {i: base + [a, i + 31, 0] for i, a in zip(ids, labels, strict=True)}
            for win, draw in product(ids, repeat=2):
                j, edits = change(seqs, ids, win, draw)
                self.assertEqual(j, 4 if len(set(labels)) == 1 else 3)
                for arm, k in zip(ARMS, (0, 4, win, draw), strict=True):
                    expected = seqs[k][j]
                    self.assertEqual(
                        edits[arm],
                        None if expected == seqs[win][j] else (j, expected, 2),
                    )

    def test_eos(self):
        j, v = change({2: [66, 0], 3: [66, 45, 0]}, [2, 3], 2, 2)
        self.assertEqual(j, 1)
        self.assertEqual(v["Late"], (1, 45, 2))
        for ids in ([2], [2, 4]):
            j, v = change({i: [66, 0] for i in ids}, ids, 2, 2)
            self.assertIsNone(j)
            self.assertTrue(all(x is None for x in v.values()))

    def test_view(self):
        r = dict(k=4, pass_idxs=[1], is_tie=False)
        self.assertEqual(display(r, "original"), [0, 1, 2, 3])
        self.assertEqual(display(r, "first"), [1, 0, 2, 3])
        self.assertEqual(display(r, "last"), [0, 2, 3, 1])

    def test_strict(self):
        r = dict(
            pass_idxs=[1],
            gold="1/2",
            candidates=[r"\boxed{1}", r"\boxed{\frac{1}{2}}", r"\boxed{-2}"],
        )
        self.assertTrue(strict_eval(r))
        for s in ("missing", r"\boxed{\sqrt{2}}", r"\boxed{0.5}"):
            r["candidates"][0] = s
            self.assertFalse(strict_eval(r))

    @unittest.skipUnless(
        os.getenv("V4_TEST_TORCH") == "1", "torch execution on allocated CPU"
    )
    def test_exact_class_replacement(self):
        from v4.single_pass import total_loss
        import torch

        torch.manual_seed(7153)
        for j in (0, 12, 99):
            x = torch.randn(100, 64, dtype=torch.float64, requires_grad=True)
            a = torch.randint(0, 64, (100,))
            b = a.clone()
            b[j] = (b[j] + 27) % 64
            p = total_loss(x, a, (j, int(b[j]), 2))
            q = torch.nn.functional.cross_entropy(x, b, reduction="sum")
            torch.testing.assert_close(p, q, rtol=0, atol=1e-11)
            g = torch.autograd.grad(p, x)[0]
            h = torch.autograd.grad(q, x)[0]
            torch.testing.assert_close(g, h, rtol=0, atol=1e-14)


class PairedTest(unittest.TestCase):
    def test_panel(self):
        from v4.report_derivations import panel
        import numpy as np

        a = np.array([[1, 0, 0], [0, 1, 1], [1, 0, 1], [1, 0, 0]])
        b = 1 - a

        def block(x, n=3):
            return {
                k: np.broadcast_to(
                    x if k == "pass" else np.ones_like(x), (n, 4, 3)
                ).copy()
                for k in (
                    "pass",
                    "number",
                    "copy",
                    "length",
                    "missing",
                    "capped",
                    "any_copy",
                    "winner_copy",
                )
            }

        po = dict(
            Early=block(a),
            Late=block(b),
            Logged=block(a),
            Draw=block(b),
            base=block(b, 1),
        )
        p = panel(po, np.array([True] * 4), "pass", iterations=251)
        self.assertEqual(p["statistics"]["Early"]["gap"]["estimate"], 50.0)
        self.assertEqual(p["statistics"]["base"]["worst"]["estimate"], 25.0)
        self.assertEqual(p["contrasts"]["Early_Late"]["gap"]["estimate"], 50.0)
        self.assertEqual(p["contrasts"]["Early_Late"]["switch"]["copy"], 9)
        self.assertEqual(p["contrasts"]["Early_Late"]["reverse"]["number"], 3)
        self.assertEqual(p["contrasts"]["Logged_Draw"]["gap"]["estimate"], 100.0)
        self.assertEqual(p, panel(po, np.array([True] * 4), "pass", iterations=251))
        z = panel(po, np.array([True, False, True, True]), "pass", iterations=37)
        self.assertTrue(z["contrasts"]["Early_Late"]["gap"]["supported"])
        self.assertEqual(z["contrasts"]["Early_Late"]["reverse"]["count"], 0)


if __name__ == "__main__":
    unittest.main()
