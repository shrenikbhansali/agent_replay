"""CPU integration check with random, two-layer, 8-dimensional networks."""

import os
import unittest
import numpy as np
from v4 import stopping as s


@unittest.skipUnless(os.getenv("V4_TINY_NET") == "1", "enable the random network fixture")
class TinyNet(unittest.TestCase):
    def test_intervention(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.set_num_threads(1)
        torch.manual_seed(3)
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=2,
        )
        writer = LlamaForCausalLM(config).eval()
        other = LlamaForCausalLM(config).eval()
        docs = [[1], [1, 3, 6, 4], [1, 3], [1, 5, 12], [1, 3, 9, 16, 6, 7]]
        with torch.inference_mode():
            end = int(writer(input_ids=torch.tensor([docs[2]])).logits[0, -1].argmax())
        cfg = dict(stop=sorted({2, end, 5, 11}), pad=2)
        paths, cached, direct = s.generate(writer, cfg, docs, 13, True)
        self.assertEqual(paths.shape, (len(docs), 13))
        self.assertTrue((direct == 1).all())
        self.assertEqual(cached[2], 0)
        self.assertFalse(np.isin(paths, cfg["stop"]).any())
        for policy in [writer, other]:
            scored = s.score(policy, cfg["stop"], cfg["pad"], docs, paths)
            expected = []
            with torch.inference_mode():
                for q, row in zip(docs, paths.tolist()):
                    stop = len(row)
                    for i, k in enumerate(row):
                        x = torch.tensor([q + row[:i]])
                        z = policy(input_ids=x).logits[0, -1]
                        if z.argmax().item() in cfg["stop"] and stop == len(row):
                            stop = i
                        if policy is writer:
                            z[cfg["stop"]] = -torch.inf
                            self.assertEqual(k, z.argmax().item())
                    expected.append(stop)
            np.testing.assert_array_equal(scored, expected)
            if policy is writer:
                np.testing.assert_array_equal(cached, expected)


if __name__ == "__main__":
    unittest.main()
