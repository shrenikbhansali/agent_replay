"""Offline random Llama, byte-sized unit check for execution paths. No downloaded model."""

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from v4 import tulu_score as t, fine_score as f

torch.set_num_threads(1)
torch.manual_seed(152611)
model = LlamaForCausalLM(
    LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
    )
)
model.eval()
lengths = np.array([7, 6, 5])
prompt = np.array([3, 4, 1])
table = np.array([[1, 5, 7, 8, 10, 34, 2], [1, 7, 8, 16, 19, 2, 0], [1, 33, 78, 41, 2, 0, 0]])
with torch.inference_mode():
    s = t.batch(model, table, prompt, lengths).numpy()
    ref = np.stack([t.anchor(model, x, q, n) for x, q, n in zip(table, prompt, lengths, strict=True)])
    np.testing.assert_allclose(s, ref, rtol=1e-6, atol=1e-6)
    fine = f.masked(model, table, prompt, lengths).numpy()
    np.testing.assert_allclose(fine, ref, rtol=1e-6, atol=1e-6)
    for j, row in enumerate(table):
        ids = torch.as_tensor(row[: lengths[j]]).view(1, -1)
        labels = ids.clone()
        labels[0, : prompt[j]] = -100
        loss = float(model(input_ids=ids, labels=labels).loss)
        np.testing.assert_allclose(-s[j].sum() / (lengths[j] - prompt[j]), loss, rtol=1e-6)
print("Llama sequence totals, termination scores and masked LM loss agree.")
