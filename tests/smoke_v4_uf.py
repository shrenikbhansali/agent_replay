"""Check numerical and loss algebra on tiny random decoder instances. No weight downloads."""

from copy import deepcopy
import numpy as np
import torch
from transformers import Qwen3ForCausalLM, Qwen3Config, Olmo3Config, Olmo3ForCausalLM

from v4 import uf_bank as bank, uf_network as nn, uf_free as free


def fixture():
    rng = np.random.default_rng(4)
    items = []
    for j in range(32):
        p = rng.integers(1, 64, size=1 + j % 5).tolist()
        for m in [j % 7 + 1, j % 5 + 3]:
            items.append((p, rng.integers(1, 64, size=m).tolist()))
    tokens, q, clip, offset = [], [], [], [0]
    bank.add_batch(tokens, q, clip, offset, items, [0] * len(items))
    return dict(
        tokens=np.concatenate(tokens),
        q=np.array(q),
        offset=np.array(offset),
        clip=np.array(clip, bool),
        natural=np.arange(64).reshape(-1, 2),
    )


def objective():
    x = torch.tensor([[-3.0, -4.0], [-2.0, -1.0]], requires_grad=True)
    y = torch.tensor([[-8.0, -4.0], [-6.0, -2.0]])
    sign = torch.tensor([1.0, -1.0])
    a = nn.dpo(x, y, sign)
    b = nn.dpo(x, y, -sign)
    assert torch.allclose((a + b) / 2, nn.dpo(x, y, 0 * sign))
    assert torch.allclose(a - b, -nn.BETA * sign * ((x - y)[:, 0] - (x - y)[:, 1]))
    (a - b).sum().backward()
    assert torch.allclose(x.grad, -nn.BETA * torch.stack([sign, -sign], 1))


def check(kind):
    net, config = kind
    kw = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        attention_dropout=0.0,
        pad_token_id=0,
    )
    if net == Qwen3ForCausalLM:
        kw["head_dim"] = 8
    else:
        kw.update(sliding_window=48, layer_types=["sliding_attention", "full_attention"])
    model = net(config(**kw)).to(torch.bfloat16).eval()
    data = fixture()
    with torch.inference_mode():
        ref = nn.lp(model, data, list(range(64)), 0).numpy()
        for k in range(12):
            ids, q, m = nn.examples(data, np.array([k]), 0)
            seq = torch.as_tensor(ids)
            logits = model(input_ids=seq, use_cache=False).logits[0, q[0] - 1 : -1]
            actual = -torch.nn.functional.cross_entropy(logits.float(), seq[0, q[0] :], reduction="sum")
            assert abs(float(actual) - ref[k]) < 0.02
    phases = list(nn.training_steps(data, "natural", list(range(32))))
    assert len(phases) == 1
    w0 = []
    w1 = []
    for sign in [1, -1, 0]:
        pol = nn.adapt(deepcopy(model), 111)
        w0.append(nn.weights(pol))
        opt = nn.optimizer(pol)
        y = np.ones(32)
        y[:16] = sign
        loss, norm = nn.update(pol, opt, data, "natural", phases[0], 0.001, ref, y, 0)
        assert abs(loss - np.log(2)) < 0.003 and norm > 0
        w1.append(nn.weights(pol))
        pol.gradient_checkpointing_disable()
        pol.eval()
        pred = free.generate(pol, dict(pad=0, stop=[2, 3]), [[3, 5, 1], [9, 4]], limit=6)
        assert len(pred) == 2 and all(len(x) <= 6 for x in pred)
        with torch.no_grad():
            assert torch.isfinite(nn.lp(pol, data, [1, 3, 9, 14], 0)).all()
    assert w0[0] == w0[1] == w0[2]
    assert len({v["digest"] for v in w1 + w0}) == 4
    print("Verified unpadded likelihoods, PEFT gradients and 3 paired updates", net.__name__)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(7)
    objective()
    for kind in [(Qwen3ForCausalLM, Qwen3Config), (Olmo3ForCausalLM, Olmo3Config)]:
        check(kind)
