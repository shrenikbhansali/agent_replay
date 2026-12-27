"""DPO intervention on larger and independent model families, without changing prior files."""

import argparse
import random
import time
import numpy as np
from tiebench import sha256_file, save_json, load_json, model_path, hx
from . import scale_data as b, uf_network as net, uf_dpo as fit, upgrade_mt as mt

SPLIT = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FUSED = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
ARMS = {"released": (0, 1), "reversed": (0, -1), "tie_aware": (None, 1)}


def adapter_modules(reader):
    return FUSED if reader == "phi14" else SPLIT


def fanout(reader, path=None):
    config = load_json((path or model_path(reader)) / "config.json")
    index = load_json((path or model_path(reader)) / "model.safetensors.index.json")["weight_map"]
    names = adapter_modules(reader)
    for j in range(config["num_hidden_layers"]):
        for n in names:
            kind = "self_attn" if n in ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            assert f"model.layers.{j}.{kind}.{n}.weight" in index
    return len(names) * config["num_hidden_layers"]


def folder(reader, arm, seed):
    assert reader in b.REGISTRY
    if arm == "base":
        assert seed == 0
        key = "ref"
    else:
        key = fit.key("natural", *ARMS[arm], seed)
    return b.LOCAL / reader / key


def inputs(reader, pack, arm, seed, ref=None, proof=None):
    if arm == "base":
        cfg = fit.config(reader, pack, None, None, None, None, None, None)
    else:
        cfg = fit.config(reader, pack, ref, b.DOMAIN, *ARMS[arm], seed, proof)
    cfg.update(
        variant=sha256_file(__file__),
        check=sha256_file(mt.__file__),
        protocol=b.PRE,
        target=list(adapter_modules(reader)),
        scaled=reader == "gr8",
        enrollment=sha256_file(b.__file__),
    )
    return cfg


def attach_scale(model, reader):
    """The fast log-probability path invokes the head without the outer HF forward."""
    scale = getattr(model.config, "logits_scaling", None)
    if reader == "gr8":
        assert scale == 16
        return model.lm_head.register_forward_hook(lambda module, args, out: out / float(scale))
    assert scale in (None, 1.0)
    return None


def load_network(reader):
    import torch
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(
        model_path(reader),
        device_map={"": 0},
        dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    m.config.use_cache = False
    assert m.config.model_type == b.REGISTRY[reader][1]
    assert next(m.parameters()).is_cuda
    return m


def adapt(base, reader, seed):
    if reader != "phi14":
        policy = net.adapt(base, seed)
    else:
        import torch
        from peft import get_peft_model, LoraConfig

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(FUSED),
        )
        policy = get_peft_model(base, config).train()
    layers = [name for name, p in policy.named_parameters() if p.requires_grad]
    assert len(layers) == 2 * fanout(reader) and all(".lora_" in name for name in layers)
    return policy


def train(base, reader, x, ref, pad, cfg, dst, groups, labels):
    import torch

    tic = time.monotonic()
    policy = adapt(base, reader, cfg["seed"])
    record = dict(config=cfg, device=fit.information(), initial=net.weights(policy))
    opt = net.optimizer(policy)
    loss, norm = [], []
    for step, sub in enumerate(groups):
        value, grad = net.update(
            policy, opt, x, b.DOMAIN, sub, net.lr(step, len(groups)), ref, labels, pad
        )
        assert np.isfinite(value) and np.isfinite(grad)
        loss.append(value)
        norm.append(grad)
        if step in (0, 7) or (step + 1) % 32 == 0:
            print(
                reader,
                dst.name,
                step + 1,
                "avg",
                round(np.mean(loss[-32:]), 4),
                "maxGB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "sec",
                round(time.monotonic() - tic, 1),
                flush=True,
            )
    record.update(loss=loss, norm=norm, final=net.weights(policy))
    assert record["final"]["digest"] != record["initial"]["digest"]
    policy.save_pretrained(str(dst / "adapter"), save_embedding_layers=False, safe_serialization=True)
    record.update(adapter=fit.digest(dst), seconds=time.monotonic() - tic)
    proof = save_json(dst / "fit.json", record)
    policy.gradient_checkpointing_disable()
    return policy.eval(), proof


def anchors(x, first):
    # Reference and fit are checked on exactly the same test documents.
    order = np.argsort(np.diff(x["offset"])[first:], kind="stable") + first
    assert len(order) >= 24
    return order[np.linspace(0, len(order) - 1, 24, dtype=int)]


def verify_scores(x, dst, rec, cfg, arm):
    first = rec["sizes"]["train"]
    ids = anchors(x, first)
    scores, receipt = fit.read_parts(x, dst, 0 if arm == "base" else first, cfg)
    p = load_json(dst / "numerical.json")
    assert p["input"] == receipt and p["ids"] == ids.tolist()
    v = (
        mt.validate(x, scores, ids, p["native"])
        if arm == "base"
        else mt.validate(x, np.nan_to_num(scores, nan=0.0), ids, p["native"])
    )
    assert v == p["test"] and v["agree"]
    return scores, sha256_file(dst / "numerical.json")


def reference(reader, x, rec, pack):
    return verify_scores(x, folder(reader, "base", 0), rec, inputs(reader, pack, "base", 0), "base")


def setup(reader, arm, seed, x, rec, pack):
    if arm == "base":
        return inputs(reader, pack, arm, seed), None, None, None
    ref, stamp = reference(reader, x, rec, pack)
    groups, labels, cert = fit.prepare(x, b.DOMAIN, *ARMS[arm], seed, reader)
    return inputs(reader, pack, arm, seed, stamp, cert), groups, labels, ref


def execute(reader, arm, seed):
    import torch
    from peft import PeftModel

    dst = folder(reader, arm, seed)
    dst.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    x, rec, pack = b.load(reader, weights=True)
    cfg, groups, labels, ref = setup(reader, arm, seed, x, rec, pack)
    first = rec["sizes"]["train"]
    start = first if arm != "base" else 0
    if (dst / "numerical.json").exists():
        print("Existing", verify_scores(x, dst, rec, cfg, arm)[1])
        return
    print(reader, dst.name, hx(cfg), flush=True)
    base = load_network(reader)
    hook = attach_scale(base, reader)
    if arm == "base":
        model, digest = base.eval(), None
    elif (dst / "fit.json").exists():
        _, digest = fit.verify_fit(cfg, dst)
        model = PeftModel.from_pretrained(base, str(dst / "adapter"), is_trainable=False).eval()
    else:
        model, digest = train(base, reader, x, ref, rec["pad"], cfg, dst, groups, labels)
    if not (dst / "complete.json").exists():
        fit.evaluate(model, dst, x, rec["pad"], cfg, digest, start)
    values, receipt = fit.read_parts(x, dst, start, cfg)
    if hook is not None:
        hook.remove()
    ids = anchors(x, first)
    off = x["offset"]
    with torch.inference_mode():
        native = [mt.masked(model, x["tokens"][off[i] : off[i + 1]], int(x["q"][i])) for i in ids]
    test = mt.validate(x, np.nan_to_num(values, nan=0.0), ids, native)
    record = dict(input=receipt, ids=ids.tolist(), native=native, test=test, device=fit.information())
    save_json(dst / "numerical.json", record, privacy_check=False)
    print(test, flush=True)
    print("Verified", dst.name, verify_scores(x, dst, rec, cfg, arm)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=b.REGISTRY)
    p.add_argument("arm", choices=["base", *ARMS])
    p.add_argument("seed", nargs="?", type=int, default=0)
    a = p.parse_args()
    execute(a.reader, a.arm, a.seed)
