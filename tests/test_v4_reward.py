"""Scalar score, native loading and evaluation contracts for the public mixture study."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from tiebench import sha256_file
from v4 import reward_models as m, reward_score as r, report_reward as rep


class Contract(unittest.TestCase):
    def test_orientation(self):
        p = np.arange(8).reshape(-1, 2)
        groups = np.array([0, 0, 0, 0, 1, 1, 2, 2])
        lens = np.array([5, 8] * 4)
        x = np.array([1, 0, 1, 0, 0, 1, 1, 1.0])
        y = np.array([1, 0, 0, 1, 1, 0, 1, 1.0])
        a = rep.evaluate("picked_min", p, groups, lens, [x, y], dict(control=[x, x]))
        b = rep.evaluate("picked_neg", p, groups, lens, [x, y], {})
        u = a["groups"]["all"]
        self.assertEqual((u["gains"], u["losses"]), (1, 1))
        self.assertAlmostEqual(u["difference"]["mean"], -1 / 6)
        self.assertAlmostEqual(b["groups"]["all"]["difference"]["mean"], 1 / 6)
        self.assertEqual(a["sensitivity"]["control"]["difference"]["mean"], 0.0)
        self.assertEqual(a["groups"]["resolved_margins"]["mixed"]["rows"], 3)
        for v in a, b:
            self.assertGreaterEqual(
                v["bounded"]["upper"]["mean"], v["groups"]["all"]["difference"]["mean"]
            )
            self.assertLessEqual(
                v["bounded"]["lower"]["mean"], v["groups"]["all"]["difference"]["mean"]
            )
        self.assertGreater(u["difference"]["ci6"][1], u["difference"]["ci95"][1])

    def test_lock(self):
        d = m.manifest()
        self.assertEqual(len(d), 8)
        self.assertTrue(m.index(d["rm70"]).endswith(".bin.index.json"))
        self.assertTrue(m.index(d["uf70"]).endswith(".safetensors.index.json"))
        with self.assertRaises(ValueError):
            m.validate_shards(d["rm70"], {})

    def test_shards(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "f"
            path.write_text("abc")
            meta = dict(bytes=3, sha256=sha256_file(path))
            m.check(path, meta)
            path.write_text("def")
            with self.assertRaises(ValueError):
                m.check(path, meta)
            with self.assertRaises(ValueError):
                with m.source({"files": {"f": meta}}, "f", folder):
                    self.fail()

    def test_scalar(self):
        estimates = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        for tol, valid in [(0.01, True), (0.11, False)]:
            v = r.assess(True, estimates, estimates[[2, 0]] + tol, {}, [2, 0])
            self.assertEqual(v["valid"], valid)

    def test_chunk(self):
        with TemporaryDirectory() as f:
            s, name = r.chunk(Path(f), dict(a="ok"), 2, [[3], [5]])
            np.savez(name, key=s, scores=np.zeros((2, 2)), job="456")
            self.assertEqual(r.read_chunk(s, name, 2)[1], "456")
            with self.assertRaises(AssertionError):
                r.read_chunk("changed", name, 2)


@unittest.skipUnless(os.getenv("V4_TINY_NET") == "1", "optional tiny CPU models")
class Native(unittest.TestCase):
    def test_models(self):
        import torch
        from safetensors.torch import save_file
        from transformers import LlamaConfig, LlamaForSequenceClassification, LlamaForCausalLM

        torch.manual_seed(541)
        for scalar, factory in [(True, LlamaForSequenceClassification), (False, LlamaForCausalLM)]:
            cfg = LlamaConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_labels=1,
                pad_token_id=None,
            )
            gold = factory(cfg).eval().to(torch.bfloat16)
            weight = gold.state_dict()
            restored = m.instantiate(cfg, scalar)
            with TemporaryDirectory() as folder:
                keyset = ["f.safetensors", "g.bin"]
                positions = {k: keyset[i % 2] for i, k in enumerate(weight)}
                files = {"config.json": {}, "tokenizer.model": {}, "pytorch_model.bin.index.json": {}}
                for f in keyset:
                    p = Path(folder) / f
                    tensors = {k: v.clone() for k, v in weight.items() if positions[k] == f}
                    if f.endswith(".bin"):
                        for level in range(cfg.num_hidden_layers):
                            k = f"model.layers.{level}.self_attn.rotary_emb.inv_freq"
                            positions[k] = f
                            tensors[k] = gold.model.rotary_emb.inv_freq.clone()
                        torch.save(tensors, p)
                    else:
                        save_file(tensors, p)
                    files[f] = dict(bytes=p.stat().st_size, sha256=sha256_file(p))
                rec = m.place(restored, dict(files=files), positions, "cpu", Path(folder))
                self.assertEqual(rec["obsolete_buffers"], 2)
                for k, v in restored.state_dict().items():
                    self.assertTrue(torch.equal(v, weight[k]))
            data = dict(
                offset=np.array([0, 4, 12]),
                q=np.array([1, 3]),
                tokens=np.array([1, 6, 9, 2, 1, 2, 3, 4, 0, 6, 7, 2]),
            )
            with torch.inference_mode():
                scores = (r.scalar if scalar else r.fine.masked)(
                    restored, *r.fine.examples(data, [0, 1])
                )
                ref = r.anchor(gold, data, [0, 1], scalar)
            self.assertTrue(r.assess(scalar, scores.numpy(), ref, data, [0, 1])["valid"])
            self.assertAlmostEqual(float(scores[0, 0]), ref[0][0], delta=0.01)


if __name__ == "__main__":
    unittest.main()
