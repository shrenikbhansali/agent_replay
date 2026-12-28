"""Independent 20B reward computation from pinned safetensors only.

One implementation uses packed grouped-query projection and direct SDPA.
A short independent comparison uses separately projected Llama layers
from transformers, a full explicit attention mask and a single sequence.
See prereg/v4_blind_transfer.md.
"""

from argparse import ArgumentParser
import gc
from hashlib import sha256
import os
from time import monotonic

import numpy as np
from tiebench import save_json, load_json
from . import RUN, regrade_pin as pin, regrade_inputs as inputs

DEST = RUN / "regrade"
MODES = ("replay", "context", "precision")
CONFIG = {
    "hidden_size": 6144,
    "num_hidden_layers": 48,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "intermediate_size": 16384,
    "hidden_act": "silu",
    "vocab_size": 92544,
    "reward_token_id": 92527,
    "rms_norm_eps": 1e-5,
    "rope_theta": 1000000,
    "rope_scaling": None,
    "bias": False,
}
BUDGET = 12288
NATIVE = 12


def state(files, dtype):
    from safetensors.torch import load_file

    info = load_json(pin.LOCAL / "config.json")
    assert all(info[k] == v for k, v in CONFIG.items())
    expected = load_json(pin.LOCAL / "model.safetensors.index.json")["weight_map"]
    v = {}
    for path in files:
        tensors = load_file(path, device="cuda:0")
        for k, value in tensors.items():
            assert expected[k] == path.name and k not in v
            v[k] = value.to(dtype=dtype)
        del tensors
    assert len(v) == 339 and len(v) == len(expected)
    return v


def score(v, ids, nt):
    import torch
    import torch.nn.functional as F

    b, n = ids.shape
    x = F.embedding(ids, v["model.tok_embeddings.weight"])
    assert b * n <= BUDGET and x.shape == (b, n, 6144)
    # Generate rotary frequencies in fp32. No scaling at these lengths.
    base = torch.arange(0, 128, 2, device=x.device, dtype=torch.float32) / 128
    inv = 1.0 / (1000000.0**base)
    ang = torch.outer(torch.arange(n, device=x.device, dtype=inv.dtype), inv)
    phase = torch.cat((ang, ang), dim=-1)
    cos = phase.cos().to(x.dtype)
    sin = phase.sin().to(x.dtype)

    def rotate(t):
        u, w = t.chunk(2, -1)
        return cos * t + sin * torch.cat((-w, u), dim=-1)

    def norm(t, scale):
        raw = t.float()
        z = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + 1e-5)
        return z.to(t.dtype) * scale

    for i in range(48):
        prefix = f"model.layers.{i}."

        def w(name):
            return v[prefix + name + ".weight"]

        y = norm(x, w("attention_norm"))
        packed = F.linear(y, w("attention.wqkv")).view(b, n, 8, 8, 128)
        queries = packed[:, :, :, :6, :].reshape(b, n, 48, 128).transpose(1, 2)
        keys = packed[:, :, :, -2, :].transpose(1, 2)
        vals = packed[:, :, :, -1, :].transpose(1, 2)
        # All pads are strictly after the last queried token. Causality
        # alone excludes those columns at every real query position.
        at = F.scaled_dot_product_attention(
            rotate(queries), rotate(keys), vals, is_causal=True, enable_gqa=True
        )
        x = x + F.linear(at.transpose(1, 2).reshape(b, n, 6144), w("attention.wo"))
        u = norm(x, w("ffn_norm"))
        g = F.silu(F.linear(u, w("feed_forward.w1"))) * F.linear(
            u, w("feed_forward.w3")
        )
        x = x + F.linear(g, w("feed_forward.w2"))
    y = norm(x[torch.arange(b, device=x.device), nt - 1], v["model.norm.weight"])
    return F.linear(y, v["v_head.weight"]).flatten().float()


def reference(weights):
    """Independent parameter mapping, no custom remote implementation."""
    import torch
    from accelerate import init_empty_weights
    from transformers import LlamaConfig, LlamaModel

    cfg = LlamaConfig(
        hidden_size=6144,
        num_hidden_layers=48,
        num_attention_heads=48,
        num_key_value_heads=8,
        intermediate_size=16384,
        hidden_act="silu",
        vocab_size=92544,
        rms_norm_eps=1e-5,
        rope_theta=1_000_000.0,
        use_cache=False,
        max_position_embeddings=32768,
        pad_token_id=2,
    )
    cfg._attn_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        model = LlamaModel(cfg)
    renamed = {
        "embed_tokens.weight": weights["model.tok_embeddings.weight"],
        "norm.weight": weights["model.norm.weight"],
    }
    for layer in range(48):
        into = f"layers.{layer}."
        base = "model." + into
        for old, new in [
            ("attention_norm", "input_layernorm"),
            ("ffn_norm", "post_attention_layernorm"),
            ("attention.wo", "self_attn.o_proj"),
            ("feed_forward.w1", "mlp.gate_proj"),
            ("feed_forward.w2", "mlp.down_proj"),
            ("feed_forward.w3", "mlp.up_proj"),
        ]:
            renamed[into + new + ".weight"] = weights[base + old + ".weight"]
        # Materialize per-projection weight matrices before applying the layer.
        src = weights[base + "attention.wqkv.weight"].split(8 * 128, dim=0)
        assert len(src) == 8
        for kind, lo, hi in (("q", 0, 768), ("k", 768, 896), ("v", 896, 1024)):
            renamed[into + "self_attn." + kind + "_proj.weight"] = torch.cat(
                [piece[lo:hi] for piece in src], dim=0
            )
    model.load_state_dict(renamed, strict=True, assign=True)
    assert all(not p.is_meta for p in model.parameters())
    return model.to("cuda").eval()


def tokens(arr, idx):
    import torch

    offsets = arr["offset"]
    n = np.diff(offsets)[idx]
    t = np.full((len(idx), max(n)), 2, np.int64)
    for j, k in enumerate(idx):
        t[j, : n[j]] = arr["tokens"][offsets[k] : offsets[k + 1]]
    assert np.all(t[np.arange(len(idx)), n - 1] == 92527)
    return torch.as_tensor(t, device="cuda"), torch.as_tensor(n, device="cuda")


def batches(x):
    sizes = np.diff(x["offset"])
    order = np.argsort(-sizes, kind="stable")
    start = 0
    while start < len(order):
        count = min(48, BUDGET // int(sizes[order[start]]))
        assert count >= 1
        yield order[start : start + count]
        start += count


def anchor(v, data, results):
    import torch

    ref = reference(v)
    candidates = np.where(np.diff(data["offset"]) <= 768)[0]
    n = min(len(candidates), NATIVE)
    assert n >= 4
    select = np.random.default_rng(477200).choice(candidates, n, replace=False)
    r, s, t = [], [], []
    for j in select:
        ids, nt = tokens(data, [j])
        full = ref(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).last_hidden_state
        r.append(
            float(torch.nn.functional.linear(full[:, -1], v["v_head.weight"]).item())
        )
        s.append(float(score(v, ids, nt).item()))
        t.append(float(results[j]))
    a, b, c = map(np.asarray, (r, s, t))
    assert np.isfinite([a, b, c]).all()
    metrics = {}
    for u, w, k in [
        (a, b, "eager_single"),
        (a, c, "eager_packed"),
        (b, c, "sdpa_padding"),
    ]:
        delta = np.abs(u - w)
        metrics[k] = dict(
            mae=float(np.mean(delta)),
            peak=float(delta.max()),
            correlation=float(np.corrcoef(u, w)[0, 1]),
            changed=int(np.count_nonzero(delta)),
        )
    del ref
    return dict(n=n, methods=metrics)


def finish(task, mode, record, arr, check=False):
    p = DEST / f"{task}_{mode}.npz"
    if not check and not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp-" + str(os.getpid()) + ".npz")
        np.savez_compressed(tmp, score=arr)
        tmp.replace(p)
    with np.load(p, allow_pickle=False) as data:
        scores = data["score"]
        assert scores.dtype == np.float32 and np.array_equal(scores, arr)
    assert np.all(np.isfinite(scores))
    record["values"] = sha256(scores.tobytes()).hexdigest()
    path = DEST / f"{task}_{mode}.json"
    if not check and not path.exists():
        save_json(path, record)
    assert record == load_json(path)


def study(v, task, mode):
    import torch
    import transformers

    data = inputs.load(task, mode)
    n = len(data["offset"]) - 1
    record = dict(
        program=pin.sha(__file__),
        job=os.environ["SLURM_JOB_ID"],
        torch=str(torch.__version__),
        model=pin.sha(pin.MODEL),
        inputs=pin.sha(inputs.OUTPUT / "inputs" / (task + ".json")),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),
        name=task,
        mode=mode,
        precision=str(v["v_head.weight"].dtype),
        budget=BUDGET,
    )
    values = np.full(n, np.nan, np.float32)
    begin = monotonic()
    total = 0
    for i, idx in enumerate(batches(data), 1):
        t, nt = tokens(data, idx)
        scores = score(v, t, nt).cpu().numpy()
        assert np.isfinite(scores).all() and np.isnan(values[idx]).all()
        values[idx] = scores
        total += len(idx)
        if i % 64 == 0 or total == n:
            print(
                task,
                mode,
                "scored",
                total,
                n,
                round(monotonic() - begin, 1),
                flush=True,
            )
    assert total == n
    record.update(samples=n, batches=i)
    audit = anchor(v, data, values)
    print(task, mode, audit, flush=True)
    record["checks"] = audit
    record["seconds"] = monotonic() - begin
    record["peak"] = torch.cuda.max_memory_allocated()
    finish(task, mode, record, values)


def checked(task, mode):
    record = load_json(DEST / f"{task}_{mode}.json")
    assert (
        record["program"] == pin.sha(__file__) and pin.sha(pin.MODEL) == record["model"]
    )
    assert record["inputs"] == pin.sha(inputs.OUTPUT / "inputs" / (task + ".json"))
    data = inputs.load(task, mode)
    p = DEST / f"{task}_{mode}.npz"
    with np.load(p, allow_pickle=False) as f:
        vals = f["score"]
    assert record["values"] == sha256(vals.tobytes()).hexdigest()
    assert vals.shape == (len(data["offset"]) - 1,)
    finish(task, mode, record.copy(), vals, True)
    return vals[data["ref"]], record


def main(tasks):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    with pin.shards() as files:
        for dtype in [torch.float16, torch.bfloat16]:
            if all(
                (DEST / f"{task}_{m}.json").is_file()
                for task in tasks
                for m in MODES
                if (m == "precision") == (dtype == torch.bfloat16)
            ):
                continue
            v = state(files, dtype)
            print("loaded", dtype, flush=True)
            with torch.inference_mode():
                for task in tasks:
                    for mode in (
                        ["precision"]
                        if dtype == torch.bfloat16
                        else ["replay", "context"]
                    ):
                        if (DEST / f"{task}_{mode}.json").is_file():
                            checked(task, mode)
                            continue
                        torch.cuda.reset_peak_memory_stats()
                        study(v, task, mode)
                        gc.collect()
                        torch.cuda.empty_cache()
            del v
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("tasks", choices=inputs.TASKS, nargs="+")
    a = p.parse_args()
    main(a.tasks)
