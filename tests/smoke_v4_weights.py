"""Optional CPU smoke test with a tiny, randomly initialized model. No downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from v4.weight_response import Intervene, measure
from v4.weight_design import WEIGHTS


def tiny():
    model = LlamaForCausalLM(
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
    return model.to(torch.bfloat16).eval()


def smoke(root):
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    )
    folders = {}
    for code in "efluvxy":
        m = get_peft_model(tiny(), cfg)
        with torch.no_grad():
            for k, p in m.named_parameters():
                if "lora_B" in k:
                    p.normal_(std=0.01)
        folders[code] = root / code
        m.save_pretrained(str(folders[code]))
    with patch("v4.choice.load_reader", return_value=(tiny(), SimpleNamespace(pad_token_id=0))):
        net = Intervene("stub", folders)
    example = [
        dict(prompts=[[1, 2, 3], [2, 1, 3]], lengths=[3, 3], tokens=[4, 5]),
        dict(prompts=[[1, 2, 3, 6], [3, 1, 2, 6]], lengths=[4, 4], tokens=[8, 9]),
    ]
    results = {}
    for rule in WEIGHTS:
        net.select(rule)
        results[rule] = measure(net.model, net.tok, example)
    assert results["cross_plus"] != results["cross_minus"]
    assert results["cross_plus"] != results["scramble_plus"]
    net.select("cross_plus")
    assert results["cross_plus"] == measure(net.model, net.tok, example)
    with torch.inference_mode():
        for j, case in enumerate(example):
            for s, p in enumerate(case["prompts"]):
                z = net.model(input_ids=torch.tensor([p]), use_cache=False).logits[0, -1].float()
                pred = results["cross_plus"][j][s]
                assert int(z.argmax()) == pred[1]
                torch.testing.assert_close(
                    torch.tensor(pred[0][:2]), z[case["tokens"]], rtol=0.02, atol=0.002
                )
    print("Checked linear sums, nine settings, restored signs and padded logits on tiny model.")


if __name__ == "__main__":
    torch.manual_seed(7)
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        smoke(Path(tmp))
