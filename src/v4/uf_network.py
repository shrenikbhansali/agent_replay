"""Length-aware, response-only DPO operations. Torch imports stay on compute nodes."""

import hashlib
import math

import numpy as np

from tiebench import model_path

BETA = 0.05
RATE = 5e-5
BATCH = 32
TRAIN_CAP = 5120
EVAL_CAP = 10240
HEAD_CAP = 1024


def lr(i, n):
    steps = max(1, int(n * 0.05))
    if i < steps:
        return RATE * (i + 1) / steps
    return RATE * (1 + math.cos(math.pi * (i + 1 - steps) / (n - steps))) / 2


def load(reader):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path(reader),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        use_safetensors=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    assert model.config.model_type in ("qwen3", "olmo3")
    assert next(model.parameters()).is_cuda
    return model


def adapt(model, seed):
    from peft import LoraConfig, get_peft_model
    import torch
    import random

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    policy = get_peft_model(model, cfg)
    policy.train()
    return policy


def weights(model):
    h = hashlib.sha256()
    n = 0
    for name, z in sorted(model.named_parameters()):
        if z.requires_grad:
            assert "lora_" in name
            h.update(name.encode())
            h.update(z.detach().cpu().float().numpy().tobytes())
            n += z.numel()
    assert n > 0
    return dict(parameters=int(n), digest=h.hexdigest())


def batches(order, width, capacity, card=24, cost=1):
    """Sort by width then greedily pack. Never split a training pair."""
    ix = sorted(order, key=lambda k: (int(width[k]), int(k)), reverse=True)
    start = 0
    while start < len(ix):
        n = min(card, capacity // (cost * int(width[ix[start]])))
        assert n >= 1
        yield ix[start : start + n]
        start += n


def training_steps(data, domain, order):
    index = data[domain]
    length = np.diff(data["offset"])
    size = length[index].max(1)
    assert len(order) == len(index) and len(order) % BATCH == 0
    for start in range(0, len(order), BATCH):
        ids = order[start : start + BATCH]
        groups = list(batches(ids, size, TRAIN_CAP, card=8, cost=2))
        assert sorted(sum(groups, [])) == sorted(ids)
        yield groups


def examples(data, docs, pad):
    """Right-padding is invisible to a causal transformer at all real positions."""
    offset = data["offset"]
    q = data["q"][docs].astype(np.int64)
    m = offset[docs + 1] - offset[docs]
    table = np.full((len(docs), int(m.max())), pad, np.int64)
    for row, k in enumerate(docs):
        table[row, : m[row]] = data["tokens"][offset[k] : offset[k + 1]]
    return table, q, m


def lp(model, data, docs, pad):
    """One score per document. Padding and prompt targets are excluded."""
    import torch
    import torch.nn.functional as f

    table, q, m = examples(data, np.asarray(docs), pad)
    device = next(model.parameters()).device
    ids = torch.as_tensor(table, device=device)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=ids, use_cache=False).last_hidden_state
    reps = torch.cat([h[i, x - 1 : y - 1] for i, (x, y) in enumerate(zip(q, m, strict=True))])
    targets = torch.cat([ids[i, x:y] for i, (x, y) in enumerate(zip(q, m, strict=True))])
    terms = []
    for start in range(0, len(reps), HEAD_CAP):
        logits = base.lm_head(reps[start : start + HEAD_CAP])
        terms.append(
            -f.cross_entropy(logits.float(), targets[start : start + HEAD_CAP], reduction="none")
        )
    terms = torch.cat(terms)
    return torch.stack([v.sum() for v in terms.split((m - q).tolist())])


def dpo(pol, ref, sign):
    """Loss on the fixed physical presentation. Zero sign means half labels."""
    import torch
    import torch.nn.functional as f

    assert pol.shape == ref.shape == (len(sign), 2)
    residual = pol - ref
    z = BETA * (residual[:, 0] - residual[:, 1])
    return torch.where(sign == 0, -(f.logsigmoid(z) + f.logsigmoid(-z)) / 2, -f.logsigmoid(z * sign))


def optimizer(policy):
    import torch

    return torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=RATE, weight_decay=0.01
    )


def update(policy, opt, data, domain, steps, rate, ref, sign, pad):
    import torch

    assert sum(len(g) for g in steps) == BATCH
    for group in opt.param_groups:
        group["lr"] = rate
    opt.zero_grad(set_to_none=True)
    total = 0
    for group in steps:
        ids = data[domain][group]
        pol = lp(policy, data, ids.reshape(-1), pad).reshape(-1, 2)
        loss = (
            dpo(
                pol,
                torch.as_tensor(ref[ids], dtype=pol.dtype, device=pol.device),
                torch.as_tensor(sign[group], dtype=pol.dtype, device=pol.device),
            ).sum()
            / BATCH
        )
        loss.backward()
        total = total + loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return float(total.item()), float(norm.item())
