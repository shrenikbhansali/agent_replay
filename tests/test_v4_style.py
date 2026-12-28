"""Native endpoint checks for the two decoder architectures in the style study."""
import os
import tempfile
from pathlib import Path
import unittest
import numpy as np

from v4 import style_score as s


class Layout(unittest.TestCase):
    def test_slices(self):
        x = dict(offset=np.array([0, 4, 9, 10]), tokens=np.array([1, 0, 2, 3, 9, 5, 8, 3, 1, 7]))
        b, n = s.pad(x, [2, 0], 0)
        self.assertEqual(b.tolist(), [[7, 0, 0, 0], [1, 0, 2, 3]])
        self.assertEqual(n.tolist(), [1, 4])
        with self.assertRaises(AssertionError):
            s.pad(x, [2], 7)

    def test_chunk(self):
        with tempfile.TemporaryDirectory() as p:
            f = Path(p) / "example.npz"
            np.savez(f, scores=[1.5, 2.0], digest="aa", job="tt")
            values, job = s.unpack(f, [1, 2], "aa")
            self.assertEqual(job, "tt")
            self.assertEqual(values.tolist(), [1.5, 2.0])
            with self.assertRaises(AssertionError):
                s.unpack(f, [1, 2], "a")
            with self.assertRaises(AssertionError):
                s.unpack(f, [1], "aa")

    @unittest.skipUnless(os.getenv("V4_TINY_NET"), "Optional local transformers runtime")
    def test_no_mask(self):
        import torch
        from transformers import (LlamaConfig, Qwen3Config, AutoModelForSequenceClassification)
        from accelerate import init_empty_weights

        torch.manual_seed(789)
        x = dict(offset=np.array([0, 4, 9, 10]), tokens=np.array([1, 0, 2, 3, 9, 5, 8, 3, 1, 7]))
        for cls in (LlamaConfig, Qwen3Config):
            cfg = cls(vocab_size=24, num_hidden_layers=2, intermediate_size=48,
                      hidden_size=32, head_dim=8, num_attention_heads=4, num_key_value_heads=2,
                      num_labels=1, pad_token_id=0, max_position_embeddings=128)
            cfg.use_cache = False
            cfg._attn_implementation = "sdpa"
            src = AutoModelForSequenceClassification.from_config(cfg).eval().bfloat16()
            with init_empty_weights(include_buffers=False):
                m = AutoModelForSequenceClassification.from_config(cfg).eval()
            for k, v in src.state_dict().items():
                s.rm.attach(m, k, v, "cpu")
            assert not any(p.is_meta for p in m.parameters())
            with torch.inference_mode():
                a = s.score(m, x, [1, 2, 0])
                b = np.concatenate([s.score(src, x, [i], native=True) for i in [1, 2, 0]])
            np.testing.assert_allclose(a, b, atol=0.01)
            self.assertGreater(s.compare(np.tile(a, 11), np.tile(b, 11))["correlation"], 0.99)


if __name__ == "__main__":
    unittest.main()
