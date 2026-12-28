from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from v4 import coupling_fit as fit


def example(n=68):
    rng = np.random.default_rng(954)
    length = rng.integers(6, 11, n * 4)
    return dict(
        tokens=rng.integers(1, 64, length.sum()),
        q=np.full(n * 4, 3),
        offset=np.r_[0, np.cumsum(length)],
        read=rng.random((n, 4)).argsort(1),
        pad=np.array([0]),
    )


@unittest.skipUnless(os.getenv("V4_TINY_NET"), "optional tiny model and Torch checks")
class Learn(unittest.TestCase):
    def test_gradients(self):
        import torch

        vals = torch.tensor(
            list(product(range(-2, 3), repeat=4)),
            dtype=torch.float64,
            requires_grad=True,
        )
        m = torch.ones(len(vals), dtype=torch.bool)

        def obj(x):
            return [fit.loss(vals, x, q) for q in (m, ~m)]

        one, two = obj(vals.detach())
        dx, dy = (
            torch.autograd.grad(z.sum(), vals, create_graph=True)[0] for z in [one, two]
        )
        self.assertTrue(torch.equal(one, two) and torch.equal(dx, dy))
        dxy = torch.autograd.grad((dx - dy)[:, 0].sum(), vals)[0]
        torch.testing.assert_close(
            dxy[:, 2], torch.full_like(dxy[:, 2], -(fit.nn.BETA**2) / 8)
        )
        a, b = obj(torch.zeros_like(vals))
        direction = torch.sign((vals[:, 0] - vals[:, 1]) * (vals[:, 2] - vals[:, 3]))
        nz = direction != 0
        self.assertTrue(torch.equal(direction[nz], torch.sign((b - a)[nz])))
        self.assertTrue(torch.equal(a[~nz], b[~nz]))

    def test_fork(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        import torch
        from copy import deepcopy

        torch.manual_seed(2032)
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            num_key_value_heads=2,
        )
        model = LlamaForCausalLM(cfg).eval()
        a = example()
        ref, _ = fit.f.measure(model, a, 0)
        seed = fit.b.SEEDS[0]
        d = fit.b.design("uf", seed, 64)
        o = fit.f.make_order(a, d)
        packet = dict(updates=len(o), seed=seed)
        ans, meta = fit.fit(deepcopy(model), a, ref, d, o, packet, 0)
        self.assertTrue(meta["shared"]["grad_equal"])
        self.assertNotEqual(
            meta["arms"]["x"]["final"]["digest"], meta["arms"]["y"]["final"]["digest"]
        )
        inverse = dict(d, assigned=1 - d["assigned"])
        rev, invm = fit.fit(deepcopy(model), a, ref, inverse, o, packet, 0)
        self.assertEqual(meta["fork"], invm["fork"])
        np.testing.assert_array_equal(ans, rev[::-1])
        with TemporaryDirectory() as t:
            root = Path(t)
            fit.f.write_scores(root, ans, dict(config=packet, fit=meta))
            np.testing.assert_array_equal(fit.read(root, packet, len(ref))[0], ans)
            with self.assertRaises(AssertionError):
                fit.read(root, dict(packet, updates=7), len(ref))


class Measures(unittest.TestCase):
    def test_null_and_perfect(self):
        from v4 import report_coupling as rep

        n, h = 64, 4
        d = [fit.b.design("hs", k, n) for k in fit.b.SEEDS]
        q = example(n + h)
        order = rep.coords(q)
        rng = np.random.default_rng(222)
        ref = rng.integers(-160, -30, size=order.size).astype(float)
        length = (np.diff(q["offset"]) - q["q"])[order]
        shared = np.broadcast_to(ref[order], (len(d), 2, n + h, 4)).copy()
        baseline = rep.st.analyze(shared, ref[order], length, d, 33)
        for k, v in baseline.items():
            self.assertAlmostEqual(v["recovery"]["recover"]["mean"], 50.0)
        self.assertEqual(baseline["gain"]["test"]["p"], 1.0)
        shared[:, :, :] = ref[order] + np.array([9.0, 7.0, 5.0, 1.0])
        for k, des in enumerate(d):
            for arm in (0, 1):
                ix = np.flatnonzero(des["assigned"] == arm)
                shared[k, arm, ix, 2:] = ref[order[ix, 2:]] + np.array([1.0, 5.0])
            raw = shared[k].reshape(2, -1)[:, order.ravel().argsort()]
            self.assertEqual(rep.independent(raw, ref, q, des), 100.0)
        m = rep.st.analyze(shared, ref[order], length, d, 49)["gain"]
        self.assertEqual(m["recovery"]["recover"]["mean"], 100.0)
        self.assertEqual(m["test"]["exact"], 2.0 ** (-95))
        self.assertEqual(m["recovery"]["accuracy_advantage"]["mean"], 0.0)
        self.assertEqual(m["recovery"]["winner_only"]["mean"], 50.0)
        self.assertGreater(m["recovery"]["loss_advantage"]["mean"], 0.0)
        self.assertEqual(m["held"]["MN"]["mean"], 100.0)

    def test_loss_and_ranking(self):
        from v4 import coupling_stats as st

        z = np.array(list(product(range(-2, 3), repeat=4)), float)
        g = np.stack([z, z[:, [0, 1, 3, 2]]])[None]
        r = st.scores(g)
        np.testing.assert_allclose(r["signal"][:, 0], -r["signal"][:, 1])
        np.testing.assert_allclose(r["metrics"]["M"][:, 0], r["metrics"]["N"][:, 1])
        self.assertTrue((r["signal"] * r["loss"] >= -1.0e-10).all())
        np.testing.assert_allclose(
            st.holm([0.02, 0.8, 0.02, 0.001]), [0.06, 0.8, 0.06, 0.004]
        )


if __name__ == "__main__":
    unittest.main()
