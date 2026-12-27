"""Model extension invariants. Optional network tests use tiny random toy weights only."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from v4 import scale_data as b, scale_fit as f, report_scale as s


class SameHistory(unittest.TestCase):
    def test_date(self):
        self.assertEqual(b.fixed_template("gr8", "strftime_now('%B %d, %Y')"), "'December 27, 2026'")
        self.assertEqual(b.fixed_template("ms24", 'strftime_now("%Y-%m-%d")'), '"2026-12-27"')
        self.assertEqual(b.fixed_template("phi14", "{{ prompt }}"), "{{ prompt }}")
        for name in b.REGISTRY:
            with self.assertRaises(AssertionError):
                b.fixed_template(name, "strftime_now('%m/%d')")

    def test_pair_names(self):
        self.assertEqual(f.folder("o332", "released", 143101).name, "natural_00p_143101")
        self.assertEqual(f.folder("ms24", "tie_aware", 143103).name, "natural_soft_143103")
        with self.assertRaises(AssertionError):
            f.folder("o332", "base", 143103)
        self.assertEqual(len(f.adapter_modules("gr8")), 7)
        self.assertEqual(len(f.adapter_modules("phi14")), 4)

    def test_summary(self):
        # A small aggregate with two strict strata that move in opposite directions.
        groups = np.arange(6)
        records = [
            dict(unique=True, slot=(0, 1) if z == 0 else (1, 0), train_overlap=False)
            for z in [0, 0, 0, 1, 1, 1]
        ]
        ids = np.arange(12).reshape(6, 2)
        ref = np.arange(12, dtype=float) - 42
        length = 2 + np.arange(12)
        left = np.where(np.arange(12) % 2 == 0, np.repeat([1] * 3 + [-1] * 3, 2), 0.0)
        models = dict(released=ref[None, :] + left, reversed=ref[None, :] - left)
        z = s.natural.internal(
            "strict", records, groups, ids, ref, length, np.zeros(12, bool), models, draws=50
        )
        stats = z["differences"]
        self.assertAlmostEqual(stats["earlier"]["point"], 100)
        self.assertAlmostEqual(stats["later"]["point"], -100)
        self.assertAlmostEqual(stats["all"]["point"], 0)
        with patch.object(s.data.d.h, "load_pairs", return_value=(None, None, groups)):
            checked = s.corrected_tests("strict", records, ids, ref, stats["order_change"], models)
        np.testing.assert_allclose(checked["ci15"], [100, 100])

    def test_cluster(self):
        x = np.arange(20, dtype=float).reshape((2, 10))
        groups = np.array([0, 0, 0, 1, 2, 3, 4, 5, 5, 6])
        measured = s.confidence(x, groups, draws=500)
        independent = s.report.prompt_bootstrap(groups, dict(score=(x, np.ones(10, bool))), draws=500)[
            "score"
        ]
        np.testing.assert_allclose(measured["ci975"], independent["ci975"])
        self.assertEqual(measured["groups"], 7)
        self.assertAlmostEqual(measured["point"], x.mean())

    def test_token_identity(self):
        x = dict(q=np.array([2, 1]), offset=np.array([0, 4, 7]), tokens=np.array([1, 2, 3, 4, 2, 3, 4]))
        self.assertEqual(b.same_prompt(x, x, 0, 0), (True, True))
        self.assertEqual(b.same_prompt(x, x, 0, 1), (False, True))
        z = {**x, "tokens": np.array([1, 2, 3, 4, 2, 3, 8])}
        self.assertEqual(b.same_prompt(z, x, 1, 1), (True, False))

    def test_check_position(self):
        d = dict(offset=np.arange(105) * 22)
        idx = f.anchors(d, 30)
        self.assertEqual(len(idx), len(set(idx)))
        self.assertEqual(idx[0], 30)
        self.assertEqual(idx[-1], 103)
        model = SimpleNamespace(config=SimpleNamespace(logits_scaling=1.0))
        with self.assertRaises(AssertionError):
            f.attach_scale(model, "gr8")
        self.assertIsNone(f.attach_scale(model, "phi14"))


@unittest.skipUnless(os.getenv("V4_TINY_NET") == "1", "enable the random network fixture")
class ToyReader(unittest.TestCase):
    def test_scaled_and_fused(self):
        import torch
        from transformers import GraniteConfig, GraniteForCausalLM, Phi3Config, Phi3ForCausalLM

        torch.set_num_threads(1)
        torch.manual_seed(11)
        spec = dict(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
            num_key_value_heads=2,
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=1,
            max_position_embeddings=64,
            use_cache=False,
        )
        models = (
            ("gr8", GraniteForCausalLM(GraniteConfig(logits_scaling=16.0, **spec))),
            ("phi14", Phi3ForCausalLM(Phi3Config(original_max_position_embeddings=64, **spec))),
        )
        x = dict(
            tokens=np.array([1, 2, 3, 16, 5, 2, 1, 6, 2]),
            offset=np.array([0, 6, 9]),
            q=np.array([2, 1], int),
        )
        for reader, model in models:
            model.eval()
            hook = f.attach_scale(model, reader)
            with patch.object(f, "fanout", return_value=2 * len(f.adapter_modules(reader))):
                tuned = f.adapt(model, reader, 143101)
            v = f.net.lp(tuned, x, [0, 1], 0)
            (-v.mean()).backward()
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0 for p in tuned.parameters())
            )
            tuned.eval()
            if hook is not None:
                hook.remove()
            with torch.inference_mode():
                raw = [
                    f.mt.masked(tuned, x["tokens"][a:z], prefix)
                    for a, z, prefix in [(0, 6, 2), (6, 9, 1)]
                ]
            np.testing.assert_allclose(v.detach().numpy(), raw, atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
