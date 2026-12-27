"""Checks for the identical bag of labeled examples and saved adapter transitions."""

from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import unittest
import numpy as np
from v4 import sequence_fit as f, report_sequence as r


class History(unittest.TestCase):
    def test_balanced(self):
        steps = [[list(range(i, i + 32))] for i in range(0, 16384, 32)]
        E = np.ones(16384)
        E[1::7] = 0
        P = E.copy()
        P[1::7] = 1
        P[1::14] = -1
        N = 2 * E - P
        signs = dict(P=P, N=N, E=E)
        d = f.balance(steps, signs)
        self.assertEqual(d["tied"], (E == 0).sum())
        self.assertTrue(np.array_equal(f.objective(signs, "PNE"), f.objective(signs, "EEE")))
        self.assertFalse(np.array_equal(f.objective(signs, "NNE"), f.objective(signs, "PPE")))
        with self.assertRaises(AssertionError):
            f.balance(steps, dict(signs, N=P))
        N[0] = -1
        with self.assertRaises(AssertionError):
            f.balance(steps, signs)

    def test_cluster(self):
        a = np.array([[1.0, 2.0, 3.0, 4.0]])
        z = r.estimate(dict(f=a, g=-a), np.array([1, 1, 1, 1]), 150)
        for k, e in zip("fg", (2.5, -2.5), strict=True):
            self.assertEqual(z[k]["ci8"], [e, e])
        a = np.stack([a[0], a[0] + 1, a[0] - 1])
        z = r.estimate(dict(f=a, g=-a), np.array([1, 1, 2, 3]), 400)
        self.assertEqual(z["f"]["by_seed"], [2.5, 3.5, 1.5])
        np.testing.assert_allclose(z["f"]["ci8"], -np.array(z["g"]["ci8"])[::-1])

    def test_switch(self):
        ctx = dict(task="natural", indices={"arena": slice(0, 6)})
        g = (np.arange(3), np.arange(3), np.array([0, 1, 1]), np.array([1, 1, 0]))
        z = (np.arange(6).reshape(-1, 2), np.zeros(6), np.ones(6), np.zeros(6, dtype=bool))
        v = np.array([1.0, -2.0, 1.0, -1.0, 3.0, -2.0])
        b = dict(P=v, N=-v, NP=v, PN=-v, NPE=np.zeros(6), PNE=np.zeros(6))
        with patch.object(f.h, "frame", return_value=z), patch.object(r, "design", return_value=g):
            p = r.score_panel(ctx, [b], "arena", "common", 100)
        self.assertAlmostEqual(p["accuracy"]["recent"]["point"], 100)
        self.assertAlmostEqual(p["changes"]["recent_reward"]["point"], -100 / 3)
        self.assertAlmostEqual(p["rates"]["NPE"]["accuracy"], 50)
        self.assertIsNone(p["fraction_remaining"])

    def test_lie_sign(self):
        # U_P(U_N) - U_N(U_P) on two distinct quadratics at x=2.
        x = 2
        a = lambda z: 3 * z + 1
        b = lambda z: 4 * z - 7
        eta = 0.01
        P = lambda z: z - eta * a(z)
        N = lambda z: z - eta * b(z)
        self.assertAlmostEqual((P(N(x)) - N(P(x))) / eta**2, 3 * b(x) - 4 * a(x))


@unittest.skipUnless(os.getenv("V4_TINY_NET") == "1", "optional tiny CPU network")
class Train(unittest.TestCase):
    def test_adapter(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from copy import deepcopy
        from pathlib import Path
        import torch

        torch.manual_seed(861)
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=1,
            num_key_value_heads=2,
        )
        base = LlamaForCausalLM(cfg)
        active = f.net.adapt(deepcopy(base), 143101)
        ref = np.zeros(64)
        groups = [list(range(i, i + 8)) for i in range(0, 32, 8)]
        signs = np.array([(-1) ** i for i in range(32)])
        ids = np.arange(64).reshape(32, 2)
        dat = dict(
            natural=ids,
            votes=np.column_stack((ids, [-1] * 32)),
            q=np.ones(64, dtype=int),
            offset=np.arange(65) * 4,
            tokens=np.random.default_rng(29).integers(1, 64, size=256),
        )
        ctx = dict(task="natural", rec={"pad": 0}, data=dat, ref=ref)
        f.step(active, f.net.optimizer(active), ctx, groups, signs, 1e-4)
        prev = f.net.weights(active)
        with TemporaryDirectory() as t:
            active.save_pretrained(str(Path(t) / "adapter"), save_embedding_layers=False)
            continued = f.restore(base, t, 143101, prev)
        self.assertEqual(prev, f.net.weights(continued))
        refopt = f.net.optimizer(active)
        opt = f.net.optimizer(continued)
        self.assertFalse(opt.state)
        a = f.step(active, refopt, ctx, groups, -signs, 1e-4)
        b = f.step(continued, opt, dict(ctx, task="votes"), groups, -signs, 1e-4)
        np.testing.assert_allclose(a, b)
        self.assertEqual(f.net.weights(active), f.net.weights(continued))
        self.assertNotEqual(prev, f.net.weights(active))


if __name__ == "__main__":
    unittest.main()
