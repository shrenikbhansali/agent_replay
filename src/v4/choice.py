"""Constrained candidate-index readers. Only valid one-token choices are normalized."""

import hashlib
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from tiebench import model_path, hx, sha256_file


@dataclass
class Example:
    uid: str
    prompt: list
    k: int
    valid: tuple
    credit: tuple = ()
    # Nonempty credit is a probability distribution. Empty = likelihood of valid set.


def encode(tok, reader, messages, prefix="Judgment: ["):
    opts = {"enable_thinking": False} if reader in ("qwen3", "q314") else {}
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **opts)
    return tok.encode(prompt + prefix, add_special_tokens=False)


def load_reader(reader, adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = str(model_path(reader))
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.config.use_cache = False
    model.eval()
    return model, tok


def digits(tok, n=8):
    vals = []
    for i in range(n):
        ids = tok.encode(str(i), add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(("Multi-token digit", i))
        vals.append(ids[0])
    assert len(set(vals)) == n
    return vals


def logits(model, tok, rows, ids):
    n = max(map(lambda r: len(r.prompt), rows))
    # Right padding is invisible to all queried causal positions. A compact
    # vector of last-real-token indices avoids fully masked rows and lets
    # SDPA use its causal path. logits_to_keep is shared across the batch.
    tokens = torch.tensor(
        [r.prompt + [tok.pad_token_id] * (n - len(r.prompt)) for r in rows], device=model.device
    )
    ends = torch.tensor([len(r.prompt) - 1 for r in rows], device=model.device)
    idx = torch.arange(len(rows), device=model.device)
    y = model(input_ids=tokens, logits_to_keep=ends, use_cache=False)
    scores = y.logits[idx, idx, :].index_select(1, ids).float()
    ok = (
        torch.arange(len(ids), device=model.device)[None, :]
        < torch.tensor([r.k for r in rows], device=model.device)[:, None]
    )
    return scores.masked_fill(~ok, -1.0e9)


def losses(scores, rows):
    # Pad impossible logits before multiplying by a zero to avoid 0 * -inf.
    logp = scores.log_softmax(-1)
    labels = torch.tensor(
        [[i in r.valid for i in range(scores.shape[1])] for r in rows], device=scores.device
    )
    assert all(r.valid and max(r.valid) < r.k and min(r.valid) >= 0 for r in rows)
    sets = -logp.masked_fill(~labels, -1.0e9).logsumexp(-1)
    if all(not r.credit for r in rows):
        return sets
    weights = torch.tensor(
        [list(r.credit) + [0.0] * (scores.shape[1] - len(r.credit)) for r in rows], device=scores.device
    )
    ce = -(weights * logp.masked_fill(weights == 0, 0.0)).sum(-1)
    return torch.where(weights.sum(-1) > 0, ce, sets)


def train(
    model,
    tok,
    rows,
    seed,
    *,
    epochs=1,
    lr=5e-5,
    batch=8,
    micro=2,
    rank=16,
    adapter=None,
    checkpoint=True,
    continuation=False,
):
    from peft import LoraConfig, get_peft_model

    assert len(rows) % batch == 0 and batch % micro == 0
    assert all(
        not r.credit
        or (
            len(r.credit) == r.k
            and min(r.credit) >= 0
            and abs(sum(r.credit) - 1) < 1e-6
            and all(i in r.valid for i, v in enumerate(r.credit) if v)
        )
        for r in rows
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    config = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    if continuation:
        from peft import PeftModel

        assert isinstance(model, PeftModel)
        old = model.peft_config["default"]
        for key in ("r", "lora_alpha", "lora_dropout", "bias", "task_type"):
            assert getattr(config, key) == getattr(old, key)
        assert set(config.target_modules) == set(old.target_modules)
        assert any(p.requires_grad for p in model.parameters())
    else:
        model = get_peft_model(model, config)
    model.train()
    init = hashlib.sha256()
    for k, p in sorted(model.named_parameters()):
        if p.requires_grad:
            init.update(k.encode())
            init.update(p.detach().cpu().float().numpy().tobytes())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    ids = torch.tensor(digits(tok), device=model.device)
    nsteps = len(rows) * epochs // batch
    warm = max(1, int(0.05 * nsteps))
    history = []
    start = time.monotonic()
    for t in range(nsteps):
        group = rows[t * batch % len(rows) : t * batch % len(rows) + batch]
        lr_t = lr * (
            (t + 1) / warm
            if t < warm
            else 0.55 + 0.45 * math.cos(math.pi * (t - warm) / (nsteps - warm))
        )
        for g in opt.param_groups:
            g["lr"] = lr_t
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for j in range(0, batch, micro):
            sub = group[j : j + micro]
            loss = losses(logits(model, tok, sub, ids), sub).sum() / batch
            loss.backward()
            total += loss.item()
        assert math.isfinite(total)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        history.append(total)
        if (t + 1) in (1, 5, nsteps) or (t + 1) % 25 == 0:
            print(
                "fit",
                t + 1,
                nsteps,
                "mean loss",
                round(float(np.mean(history[-25:])), 4),
                "s",
                round(time.monotonic() - start, 1),
            )
    stats = dict(
        seed=seed,
        steps=nsteps,
        lr=lr,
        batch=batch,
        micro=micro,
        rank=rank,
        init=init.hexdigest(),
        n=len(rows),
        seconds=round(time.monotonic() - start, 2),
        last_loss=float(np.mean(history[-25:])),
        order=hx([r.uid for r in rows]),
        prompt_digest=hx([hx(r.prompt) for r in rows]),
        targets=hx([r.credit for r in rows]),
        valid=hx([r.valid for r in rows]),
        tokens=sum(len(r.prompt) for r in rows),
    )
    if adapter:
        model.save_pretrained(str(adapter))
        stats["adapter"] = sha256_file(adapter / "adapter_model.safetensors")
    model.gradient_checkpointing_disable()
    model.eval()
    return model, stats


@torch.inference_mode()
def infer(model, tok, rows, *, bs=16, tokens=22528):
    ids = torch.tensor(digits(tok), device=model.device)
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i].prompt))
    out = [None] * len(rows)
    start = time.monotonic()
    pos = 0
    while pos < len(rows):
        m = max(1, min(bs, tokens // len(rows[order[pos]].prompt)))
        ix = order[pos : pos + m]
        batch = [rows[i] for i in ix]
        raw = logits(model, tok, batch, ids)
        probs = raw.softmax(-1).cpu().numpy()
        assert np.isfinite(probs).all()
        for i, r, pr in zip(ix, batch, probs):
            pred = int(pr.argmax())
            out[i] = dict(
                id=r.uid,
                pick=pred,
                k=r.k,
                passed=list(r.valid),
                correct=int(pred in r.valid),
                probs=[round(float(x), 7) for x in pr[: r.k]],
            )
        pos += len(ix)
    print(
        "infer",
        len(rows),
        "s",
        round(time.monotonic() - start, 2),
        "accuracy",
        round(100 * np.mean([r["correct"] for r in out]), 2),
    )
    return out
