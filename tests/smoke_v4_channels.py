"""A single tiny CPU update reproduces the two gradient identities in both readers."""

from copy import deepcopy
import numpy as np
import torch
from transformers import Qwen3ForCausalLM, Qwen3Config, Olmo3Config, Olmo3ForCausalLM

from v4 import uf_network as net, channel_fit as fit
from smoke_v4_uf import fixture


def pointwise():
    x = torch.tensor([[-4.0, -1.0, -2.0], [-3.0, -17.0, -5.0]], dtype=torch.float64, requires_grad=True)
    r = x.detach().clone()
    s = torch.ones(2)
    al, diag = fit.losses(x, r, s)
    be, _ = fit.losses(x, r, -s)
    eq, _ = fit.losses(x, r, s * 0)
    torch.testing.assert_close(eq, (al + be) / 2)
    torch.testing.assert_close(diag[:, 0], torch.full_like(x[:, 0], 0.5))
    loss = (al - be).sum()
    grad = torch.autograd.grad(loss, x)[0]
    direct = lambda t: net.dpo(x[:, 1:], r[:, 1:], t)
    h = torch.autograd.grad((direct(s) - direct(-s)).sum(), x)[0]
    torch.testing.assert_close(grad[:, 0], torch.zeros_like(grad[:, 0]))
    torch.testing.assert_close(grad, h / 2)
    a, _ = fit.losses(x, r, s)
    g = torch.autograd.grad(a.sum(), x)[0]
    torch.testing.assert_close(g[:, 1], torch.zeros_like(g[:, 1]))
    z = x * 7
    w, d = fit.losses(z, r, s)
    a = net.dpo(z[:, [0, 2]], r[:, [0, 2]], s)
    torch.testing.assert_close(w, a)
    assert d[:, 3].min() > -1e-9


def one(lineage, config, **kw):
    model = (
        lineage(
            config(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=64,
                attention_dropout=0.0,
                pad_token_id=0,
                **kw,
            )
        )
        .to(torch.bfloat16)
        .eval()
    )
    d = fixture()
    # Four triples and 28 pairs. In this synthetic gradient test we may reuse a
    # sequence as a negative in several losses. The actual enrollment forbids it.
    d["h4"] = np.column_stack((d["natural"], np.full(32, -1)))
    d["h4"][:4, -1] = [11, 13, 15, 17]
    groups = [list(range(i, min(i + 8, 32))) for i in range(4, 32, 8)] + [list(range(4))]
    with torch.inference_mode():
        ref = net.lp(model, d, list(range(64)), 0).numpy()
    start = []
    end = []
    for a in (1, -1, 0):
        pol = net.adapt(deepcopy(model), 145801)
        opt = net.optimizer(pol)
        start.append(net.weights(pol))
        sign = np.ones(32, np.int8)
        sign[:4] = a
        loss, norm, stats = fit.update(pol, opt, d, "h4", groups, sign, 0.001, ref, 0)
        assert abs(loss - np.log(2)) < 0.005 and norm > 0
        assert len(stats) == 4 and abs(stats[0] - 0.5) < 0.002 and stats[-1] >= -1e-6
        end.append(net.weights(pol))
    assert start[0] == start[1] == start[2] and len({r["digest"] for r in start + end}) == 4
    print(lineage.__name__, "verified three changes to the rejection term")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(7)
    pointwise()
    one(Qwen3ForCausalLM, Qwen3Config, head_dim=8)
    one(
        Olmo3ForCausalLM,
        Olmo3Config,
        sliding_window=48,
        layer_types=["sliding_attention", "full_attention"],
    )
