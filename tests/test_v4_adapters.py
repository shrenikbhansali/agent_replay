import unittest
import numpy as np
from tiebench import adapters as ad


class Gate(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(337)
        self.g, self.u, self.d = [rng.normal(size=(17, 9)) for _ in range(3)]
        self.d = self.d.T.copy()
        self.rand = rng.normal
        self.pairs = {
            k: (self.rand(size=(a, 4)), self.rand(size=(4, b)))
            for k, (a, b) in [("gate", (17, 9)), ("up", (17, 9)), ("down", (9, 17))]
        }

    def test_exact_central_symmetry(self):
        x = self.rand(size=(37, 9)) @ self.rand(size=(9, 9))
        x = np.vstack([x, -x])
        z = x @ self.g.T
        actual = ((z / (1 + np.exp(-z))) * (x @ self.u.T)).mean(0)
        predicted = ad.moment(self.g, self.u, x.T @ x / len(x))
        np.testing.assert_allclose(predicted, actual, rtol=1e-12, atol=1e-12)

    def test_non_symmetric_is_not_the_identity(self):
        a = np.array([[1.0]])
        self.assertNotAlmostEqual((a / (1 + np.exp(-a)))[0, 0], ad.moment(a, a, a)[0])

    def test_basis_change_and_direct_product(self):
        h = self.rand(size=9) ** 2
        s = self.rand(size=9)
        q = self.rand(size=(4, 4))
        qinv = np.linalg.inv(q)
        other = {name: (l @ q, qinv @ r) for name, (l, r) in self.pairs.items()}
        y = ad.changes(self.g, self.u, self.d, h, s, self.pairs)
        alt = ad.changes(self.g, self.u, self.d, h, s, other)
        np.testing.assert_allclose(y, alt, atol=1e-9, rtol=1e-10)
        delta = {k: l @ r for k, (l, r) in self.pairs.items()}
        mu = np.diag(self.g @ np.diag(h) @ self.u.T) / 2
        updated = ad.moment(self.g + delta["gate"], self.u + delta["up"], h)
        expected = (self.d + delta["down"]) @ updated - self.d @ mu
        np.testing.assert_allclose(y[:, 0], s * (delta["down"] @ mu), atol=1e-11)
        np.testing.assert_allclose(y[:, 1], s * expected, atol=1e-11)
        iso = np.diag(self.g @ self.u.T) / 2
        np.testing.assert_allclose(y[:, 2], s * (delta["down"] @ iso), atol=1e-11)
        np.testing.assert_allclose(y[:, 3], s * delta["down"].sum(1), atol=1e-11)

    def test_signs_and_mask(self):
        pos = np.array([[13, 7, 2, 4, 0]])
        neg = np.array([[2, 1, 6, 4, 0]])
        y = np.array([[11.0, 3, -2, 0, 99], [1.0, 1.0, 1.0, 1.0, 1.0]])
        mask = np.array([False, True, True, True, True])
        a = ad.predict(y, pos, neg, mask)
        self.assertEqual(a["support"], 3)
        np.testing.assert_allclose(a["cosine"][:, 0], [1, 0])
        other = ad.predict(y, neg, pos, mask)
        for key in ["cosine", "means", "difference"]:
            np.testing.assert_allclose(a[key], -other[key])

    def test_permutation(self):
        from v4.uf_design import CUTS

        keys = np.array(CUTS[:7])
        x = np.vstack([keys, -keys])
        z = ad.decode(x, x)
        self.assertEqual((z["exact"], z["correct"], z["total"]), (14, 112, 112))
        self.assertEqual(z["p"], 1 / 40320)
        weak = ad.decode(np.zeros_like(x), x)
        self.assertEqual(weak["p"], 1.0)
        self.assertEqual(weak["correct"], 56)

    def test_walsh_signatures(self):
        from v4 import mlp_sign as m

        steps = m.schedule("o37", "bridge", 1, False)
        labels = np.array(
            [np.array(m.d.CUTS[j - 1]) * (1 if k == "p" else -1) for k, s, j in steps]
        )
        count = np.eye(8, dtype=int) * 8
        other = np.ones((8, 8), int)
        raw = labels[:, None, :]
        z = m.evaluate(raw, ["mock"], steps, (count, other), np.ones(8, bool))
        score = z["methods"]["cosine"]["mock"]
        self.assertEqual(score["decoder"]["correct"], 112)
        self.assertEqual(score["complement"]["correct"], 56)
        self.assertEqual(len(m.schedule("zs", "natural", 3, True)), 12)

    def test_reversed_readouts(self):
        from v4 import mlp_sign as m

        steps = m.schedule("qwen3", "short", 3, False)
        a = np.array([[17, 8, 3, 0]])
        b = np.array([[1, 10, 15, 0]])
        y = np.stack([a - b, b - a] * 3)
        p = m.evaluate(y, ["mock"], steps, (a, b), np.ones(4, bool))
        q = m.evaluate(y, ["mock"], steps, (b, a), np.ones(4, bool))
        self.assertEqual(p["methods"]["cosine"]["mock"]["correct"], 6)
        self.assertEqual(q["methods"]["cosine"]["mock"]["correct"], 0)
        self.assertEqual(p["methods"]["cosine"]["mock"]["pair_correct"], 3)
        self.assertEqual(q["methods"]["cosine"]["mock"]["pair_correct"], 0)

    def test_tiny_safetensors(self):
        import os

        if not os.environ.get("V4_TINY_NET"):
            self.skipTest("torch environment")
        import json
        import torch
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file
        from v4 import mlp_sign as m

        for post in (False, True):
            with TemporaryDirectory() as d:
                p = Path(d)
                cfg = {
                    "model_type": "olmo3" if post else "qwen3",
                    "num_hidden_layers": 2,
                    "hidden_size": 9,
                    "intermediate_size": 17,
                    "vocab_size": 5000,
                    "hidden_act": "silu",
                }
                (p / "config.json").write_text(json.dumps(cfg))
                normname = (
                    "model.layers.1."
                    + ("post_feedforward" if post else "post_attention")
                    + "_layernorm.weight"
                )
                tensors = {
                    normname: torch.ones(9) * 2,
                    "model.norm.weight": torch.ones(9) * 3,
                    "lm_head.weight": torch.randn(5000, 9),
                }
                stem = "model.layers.1.mlp."
                lora = {}
                for key, arr in zip(("gate", "up", "down"), (self.g, self.u, self.d)):
                    name = stem + key + "_proj"
                    tensors[name + ".weight"] = torch.tensor(arr).to(torch.bfloat16)
                    left, right = self.pairs[key]
                    lora["base_model.model." + name + ".lora_A.weight"] = torch.tensor(
                        right
                    )
                    lora["base_model.model." + name + ".lora_B.weight"] = torch.tensor(
                        left
                    )
                save_file(tensors, p / "base.safetensors")
                save_file(lora, p / "adapter_model.safetensors")
                (p / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {k: "base.safetensors" for k in tensors}})
                )
                (p / "adapter_config.json").write_text(
                    json.dumps(
                        dict(
                            bias="none",
                            peft_type="LORA",
                            target_modules=["gate_proj", "up_proj", "down_proj"],
                            r=4,
                            lora_alpha=8,
                        )
                    )
                )
                pref, v, parts, meta, project = m.state(p)
                self.assertEqual(v, 5000)
                self.assertEqual(pref, stem)
                self.assertTrue((parts[4] == (6 if post else 3)).all())
                self.assertTrue((parts[3] == (1 if post else 4)).all())
                result = m.factors(p, pref)
                for name, (l, r) in self.pairs.items():
                    np.testing.assert_allclose(2 * l, result[name][0])
                    np.testing.assert_allclose(r, result[name][1])
                y = ad.changes(*parts, result)
                np.testing.assert_allclose(
                    project(y), (tensors["lm_head.weight"].numpy() @ y).T
                )
                self.assertEqual(len(meta["tensors"]), 6)


if __name__ == "__main__":
    unittest.main()
