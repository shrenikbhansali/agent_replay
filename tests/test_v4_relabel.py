import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from v4 import (
    relabel_weights as w,
    report_relabel as r,
    relabel_data as b,
    relabel_score as s,
)


class Source(unittest.TestCase):
    def test_annotations(self):
        parent = dict(question="q", system="s", chosen="one", rejected="two")
        child = dict(
            prompt=b.prompt("s", "q"), chosen="one" + b.END, rejected="two" + b.END
        )
        record = dict(
            system="s",
            input="q",
            chosen="two",
            rejected="one",
            status="swapped",
            original_chosen="one",
            original_rejected="two",
            chosen_score=8,
            in_gsm8k_train=False,
        )
        self.assertEqual(b.matched(parent, child, record)[0], "switch")
        x = dict(record, in_gsm8k_train=True)
        self.assertEqual(b.matched(parent, child, x)[0], "drop_switch")
        self.assertEqual(
            b.matched(parent, child, dict(record, chosen_score=7))[0], "drop_switch"
        )
        self.assertEqual(b.matched(parent, child, dict(record, status="tie"))[0], "tie")
        with self.assertRaises(AssertionError):
            b.matched(parent, child, dict(record, status="unchanged"))
        with self.assertRaises(AssertionError):
            b.matched(parent, dict(child, rejected="two"), record)
        with self.assertRaises(AssertionError):
            b.matched(parent, child, dict(record, original_rejected="diff"))

    def test_mask_and_clipping(self):
        if not os.environ.get("V4_TINY_NET"):
            self.skipTest("requires stage tokenizer")
        tk = b.tokenizer()
        p = b.prompt("", "hi")
        rows = list(
            b.encode(
                tk,
                [
                    (p, "ok"),
                    (p, "a " * 2000),
                    (p, ""),
                    (p * 220, "ok"),
                    (p, "<|im_end|>"),
                ],
            )
        )
        self.assertEqual([x[3] for x in rows], [False, True, False, True, False])
        self.assertEqual(len(rows[1][0]), 1536)
        self.assertEqual(rows[1][2], 1536)
        self.assertEqual(rows[2][1], rows[2][2])
        self.assertEqual(rows[3][1], 1024)
        self.assertEqual(rows[4][0][rows[4][2]], 32000)

    def test_gate_dense(self):
        rng = np.random.default_rng(63)
        init = [
            rng.normal(size=x)
            for x in [(112, 16), 16, 16, (28, 16), (28, 16), (16, 28)]
        ]
        init[2] **= 2
        other = [m.copy() for m in init]
        other[-1] += rng.normal(size=other[-1].shape)
        expected = w.gated(init, other)
        np.testing.assert_allclose(expected[0], expected[1], atol=1e-10)
        np.testing.assert_allclose(w.gated(init, init), 0)
        h = np.array([[4, 7], [2, 7], [4, 7]])
        d = w.directions(init[0][:3], list(h.T), np.ones(3, bool))
        np.testing.assert_allclose(d[1], 0, atol=1e-14)

    def test_public_interval(self):
        keys = (*b.DUELS, *b.EXTERNAL)
        n = 16 * len(keys)
        a = {tag: np.arange(16 * j, 16 * (j + 1)) for j, tag in enumerate(keys)}
        a.update(
            all=np.arange(80),
            q=np.ones(n * 2, int),
            group=np.arange(n),
            offset=np.arange(n * 2 + 1) * 4,
            clip=np.zeros(n * 2, bool),
        )
        base = np.full((n * 2, 2), -6.0)
        first = base.copy()
        second = base.copy()
        first[::2] += 1
        second[::2] += 1
        second[:32:2] -= 3
        result = r.analyze(a, dict(original=base, neural=first, distil=second), 300)
        self.assertTrue(result["both_below_zero"])
        self.assertEqual(result["intervals"]["switch"]["point"], -100)
        self.assertEqual(result["intervals"]["interaction"]["point"], -100)
        self.assertEqual(result["intervals"]["all"]["point"], -20)
        ident = r.analyze(a, dict(original=base, neural=base, distil=base), 200)
        self.assertFalse(ident["both_below_zero"])
        self.assertEqual(
            ident["conditions"]["all"]["full"]["results"]["total"]["neural"], 50.0
        )

    def test_shared_prompts(self):
        groups = np.tile(np.arange(15), 2)
        values = np.tile(np.arange(15) * 3, 2)
        samples = r.bootstrap(
            groups, dict(switch=np.arange(15), keep=np.arange(15, 30)), values, 250
        )
        self.assertEqual(samples["interaction"]["ci975"], [0.0, 0.0])

    def test_anchor_parity_and_installer(self):
        if not os.environ.get("V4_TINY_NET"):
            self.skipTest("torch environment")
        import torch
        from transformers import MistralConfig, MistralForCausalLM
        from accelerate import init_empty_weights
        from safetensors.torch import save_file

        cfg = MistralConfig(
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=72,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=137,
            head_dim=8,
            max_position_embeddings=512,
            sliding_window=128,
        )
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(5)
        m = MistralForCausalLM(cfg).eval()
        with TemporaryDirectory() as directory:
            p = Path(directory) / "part.safetensors"
            save_file(m.state_dict(), p)
            with init_empty_weights(include_buffers=False):
                clone = MistralForCausalLM(cfg)
            proof = s.install(clone, p, set(m.state_dict()), torch.float32, "cpu")
            self.assertFalse(any(p.is_meta for p in clone.parameters()))
            self.assertEqual(proof["maximum"], 0.0)
            clone.eval()
            a = dict(
                tokens=np.arange(91),
                offset=np.array([0, 13, 46, 72, 91]),
                q=np.array([3, 20, 10, 17]),
                end=np.array([11, 32, 10, 19]),
            )
            with torch.inference_mode():
                refs = np.array([s.anchor(m, a, i) for i in range(4)])
                y = s.forwards(clone, s.padded(a, list(range(4)))).numpy()
            np.testing.assert_allclose(refs, y, atol=1.0e-5)
            self.assertEqual(y[2, 1], 0.0)
            self.assertEqual(y[3, 0], y[3, 1])
            self.assertTrue(
                s.numerical(y, np.tile(refs, (12, 1)), list(range(4)) * 12)["accepted"]
            )
            self.assertFalse(
                s.numerical(y, np.tile(refs, (12, 1)) + 0.09, list(range(4)) * 12)[
                    "accepted"
                ]
            )


if __name__ == "__main__":
    unittest.main()
