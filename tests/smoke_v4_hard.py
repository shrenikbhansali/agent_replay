"""Check allocations and execute all new loss masks on a local toy decoder."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from v4 import hard_credit as hc
from v4.token_credit import design, assemble
from v4.gradient_share import fresh
from v4.name_run import weights


def tiny():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        attention_dropout=0.0,
    )
    net = LlamaForCausalLM(config).to(torch.bfloat16)
    tok = SimpleNamespace(pad_token_id=0)
    groups, manifest = design(
        [
            ("x", [1, 3], [3, 1], [4, 6, 9], [4, 7, 8, 9], "tie"),
            ("y", [1, 5, 2], [2, 5, 1], [3, 2, 9], [3, 2, 9], "only1"),
        ]
    )
    rows = assemble(groups, "sym")
    gram = [[float(i == j) * (9 if i == 0 else 1) for i in range(4)] for j in range(4)]
    items = [
        dict(
            gram=gram,
            j=1,
            k=2,
            m=3,
            unit=0,
            den=26,
            regions={"first": [4, 2], "hard": [4, 5]},
        ),
        dict(j=None, k=None, m=3, unit=1, den=26),
    ]
    assert hc.amplitudes(items[0]) == (21845 / 65536, 1)
    assert hc.amplitudes(items[1]) == (0, 0)
    init = weights(fresh(deepcopy(net), 142701))
    rec = dict(initial=init, measurement=dict(items=items))
    common = None
    with patch.object(hc, "base", lambda cfg, tok: (rows, deepcopy(manifest), rec)):
        for arm in hc.ARMS:
            cfg = dict(arm=arm, seed=142701)
            w, meta = hc.training(cfg, tok)
            if common is None:
                common = meta
            assert meta == common
            assert w[4:] == rows[4:]
            direction = [1, -1, -1, 1]
            x, y = hc.signs(arm)
            for idx, (p, t, z) in enumerate(w[:4]):
                assert (
                    z[1] == 1 + x * direction[idx] * 21845 / 65536
                    and z[2] == 1 + y * direction[idx]
                )
                assert z[0] == 1
            _, stats = hc.endpoint(deepcopy(net), tok, cfg, hc)
            assert len(stats["signed_endpoint"]) == 1
    print(
        "All mask identities, a complete optimizer update and post-fit measures passed."
    )


if __name__ == "__main__":
    tiny()
