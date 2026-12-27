"""Exercise both trainer objectives with a tiny random decoder. No network."""

import torch
from copy import deepcopy
from types import SimpleNamespace
from transformers import LlamaConfig, LlamaForCausalLM

from v4.name_run import fit
from v4.token_credit import design, assemble


def train_rows(cfg, tok):
    groups, proof = design(
        [
            ("x", [1, 3], [3, 1], [4, 6, 9], [4, 7, 8, 9], "tie"),
            ("y", [1, 5, 2], [2, 5, 1], [3, 2, 9], [3, 2, 9], "only1"),
        ]
    )
    return assemble(groups, cfg["arm"]), proof


def run():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    net = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            attention_dropout=0.0,
        )
    )
    net = net.to(torch.bfloat16)
    tok = SimpleNamespace(pad_token_id=0)
    outputs = []
    for rule in ("forkF", "forkL", "sym", "allF", "tailF", "legacy"):
        shared = rule == "legacy"

        def trainer(cfg, tok):
            rows, proof = train_rows(cfg, tok)
            return ([r[:2] for r in rows] if shared else rows), proof

        d = SimpleNamespace(training=trainer, WEIGHTED=not shared)
        cfg = dict(arm="sym" if shared else rule, seed=142701)
        model, proof = fit(deepcopy(net), tok, cfg, d)
        assert proof["contract"]["steps"] == 1 and not model.training
        outputs.append(proof)
    assert len({p["initial"] for p in outputs}) == 1
    assert len({p["final"] for p in outputs}) == len(outputs)
    f, l, s, a, t, legacy = [o["losses"][0] for o in outputs]
    assert abs(f + l - 2 * s) < 1.0e-5
    assert abs(a + s - t - f) < 1.0e-5
    print(
        "Verified paired initial weights, distinct training updates, exact loss decomposition and legacy objective."
    )


if __name__ == "__main__":
    run()
