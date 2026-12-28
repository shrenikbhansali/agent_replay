"""One teacher-forced prefix suffices for the exact local gradient."""

import unittest

from v4 import single_data as d
from v4.single_pass import total_loss

try:
    import torch
except ImportError:
    torch = None


class TestSingle(unittest.TestCase):
    def test_same_input_and_continuation(self):
        x = [[3, 5, 7, 9], [3, 5, 4, 7, 9]]
        for slot in [0, 1]:
            for tag in ["F", "L"]:
                k, j, c = d.treatment(tag, x, slot, 0.8)
                self.assertEqual((k, j, c), (slot ^ int(tag == "L"), 2, None))
                for policy, edit in [
                    ("S", (2, x[1 - k][2], 1)),
                    ("R", (2, x[1 - k][2], 2)),
                    ("D", (2, -1, 0)),
                    ("N", (3, -1, 0)),
                ]:
                    self.assertEqual(
                        d.treatment(policy + tag, x, slot, 0.8), (k, j, edit)
                    )

    def test_nonties_and_end_tokens(self):
        for tag in d.ARMS:
            for s in [0, 1]:
                for a in [0, 1]:
                    pair = [None, None]
                    pair[a] = [1, 2]
                    self.assertEqual(d.treatment(tag, pair, s, 0.45), (a, None, None))
                self.assertEqual(
                    d.treatment(tag, [[4], [4]], s, 0.46)[1:], (None, None)
                )
        self.assertEqual(d.treatment("NF", [[1, 9], [1, 2, 9]], 0, 0.3), (0, 1, None))
        self.assertEqual(
            d.treatment("SL", [[1, 9], [1, 2, 9]], 0, 0.3), (1, 1, (1, 9, 1))
        )

    def test_mild(self):
        for a, h in (("Lottery", 0.5), ("MildF", 0.6), ("MildL", 0.4)):
            self.assertEqual(
                sum(d.select(a, 1, (j + 0.5) / 100) for j in range(100)), int(h * 100)
            )

    @unittest.skipIf(torch is None, "optional PyTorch")
    def test_gradient(self):
        import torch.nn.functional as F

        g = torch.Generator().manual_seed(291913)
        x = torch.randn((5, 11), dtype=torch.float64, generator=g, requires_grad=True)
        a = torch.tensor([0, 5, 3, 6, 7])
        ref = a.clone()
        ref[2] = 4

        def ce(y):
            return F.cross_entropy(x, y, reduction="sum")

        for p in [None, (2, 4, 1), (2, 4, 2), (2, -1, 0), (3, -1, 0)]:
            target = ce(a)
            if p:
                j, k, t = p
                if k < 0:
                    target = target - F.cross_entropy(x[j : j + 1], a[j : j + 1])
                else:
                    target = target * (1 - t / 2) + ce(ref) * (t / 2)
            test = total_loss(x, a, p)
            self.assertAlmostEqual(test.item(), target.item(), places=12)
            u, v = (torch.autograd.grad(z, x)[0] for z in (target, test))
            torch.testing.assert_close(u, v, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
