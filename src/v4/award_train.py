"""Paired writer updates. Each target token carries exactly one unit of total weight."""

from pathlib import Path
import math
import os
import random
import time
import torch
import torch.nn.functional as F
from tiebench import sha256_file, hx
from . import split_fit, crossover, math_generate
from .name_run import weights
from .award_data import read, store


def identity():
    return {
        Path(p).name: sha256_file(p)
        for p in (
            __file__,
            split_fit.__file__,
            crossover.__file__,
            math_generate.__file__,
        )
    }


def encode(tok, key, content):
    kwargs = {"enable_thinking": False} if key == "qwen3" else {}
    p = tok.apply_chat_template(
        [dict(role="user", content=content)],
        tokenize=True,
        add_generation_prompt=True,
        **kwargs,
    )
    if not isinstance(p, list):
        p = p["input_ids"]
    assert p and isinstance(p[0], int)
    return p


def response(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    assert ids and tok.eos_token_id not in ids
    return ids + [tok.eos_token_id]


def row(p, q, y, mask):
    # The mask gives the loss weight of the second rendering.
    assert len(y) == len(mask) and set(mask) <= {0, 0.5, 1}
    assert q is not None or not any(mask)
    assert max(len(p), len(q or [])) + len(y) <= 8192
    return p, q, y, mask


def update(model, pad, mb, denom, view):
    # Right padding cannot affect earlier causal states.
    sel = [
        (q if view else p, y, mask)
        for p, q, y, mask in mb
        if (any(mask) if view else min(mask) < 1)
    ]
    if not sel:
        return 0.0, 0.0
    width = max(len(p) + len(y) for p, y, _ in sel)
    ids = [p + y + [pad] * (width - len(p) - len(y)) for p, y, _ in sel]
    x = torch.tensor(ids, device=model.device)
    base = model.base_model.model
    h = base.model(input_ids=x, use_cache=False).last_hidden_state
    z = 0.0
    count = 0.0
    for i, (p, y, mask) in enumerate(sel):
        n = len(p)
        logits = base.lm_head(h[i, n - 1 : n + len(y) - 1]).float()
        ce = F.cross_entropy(logits, x[i, n : n + len(y)], reduction="none")
        w = torch.as_tensor(mask, device=x.device, dtype=ce.dtype)
        if not view:
            w = 1 - w
        z = z + (ce * w).sum() / denom
        count += float(w.sum())
    z.backward()
    return float(z.detach()), count


def fit(model, tok, rows, seed):
    model = split_fit.initialize(model, seed)
    init = weights(model)
    subset = list(range(len(rows)))
    random.Random(seed).shuffle(subset)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    n = math.ceil(len(rows) / 4)
    warm = max(1, int(n * 0.05))
    begin = time.monotonic()
    history = []
    total_tokens = 0
    for step in range(n):
        lr = 1e-4 * (
            (step + 1) / warm
            if step < warm
            else 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (n - warm))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        batch = [rows[i] for i in subset[step * 4 : step * 4 + 4]]
        denom = sum(len(r[2]) for r in batch)
        loss = count = 0.0
        for i in range(0, len(batch), 2):
            for v in (0, 1):
                delta, mass = update(
                    model, tok.pad_token_id, batch[i : i + 2], denom, v
                )
                loss += delta
                count += mass
        assert denom == count and math.isfinite(loss)
        total_tokens += denom
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        history.append(loss)
        if step % 25 == 0 or step + 1 == n:
            print(
                "step",
                step + 1,
                n,
                "loss",
                loss,
                "norm",
                float(norm),
                "elapsed",
                time.monotonic() - begin,
                flush=True,
            )
    final = weights(model)
    assert final != init
    model.eval()
    model.gradient_checkpointing_disable()
    model.base_model.model.disable_input_require_grads()
    stats = dict(
        initial=init,
        final=final,
        steps=n,
        order=hx(subset),
        targets=hx([rows[i][2] for i in subset]),
        tokens=total_tokens,
        losses=history,
        seconds=time.monotonic() - begin,
    )
    return model, stats


def run(target, key, arm, seed, source, compile_rows, cap, *, base=False):
    """Compile examples after loading the actual tokenizer. Resume completed batches."""
    from .recognition_infer import setup
    from peft import PeftModel

    os.umask(0o077)
    setup()
    config = dict(
        key=key, arm=arm, seed=seed, code=identity(), data=source, cap=cap, base=base
    )
    complete = target / "complete.json"
    if complete.is_file():
        verify(target, config)
        return
    start = time.monotonic()
    model, tok = math_generate.load_model(key)
    rows, prompts = compile_rows(tok)
    source_id = hx([config, rows, prompts])
    assert all(0 < len(p) <= 8192 - cap for p in prompts)
    adapter = target / "adapter"
    if base:
        info = {}
    elif (target / "fit.json").exists():
        obj = read(target / "fit.json")
        assert obj["id"] == source_id and obj["weights"] == sha256_file(
            adapter / "adapter_model.safetensors"
        )
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        info = obj["stats"]
    else:
        model, info = fit(model, tok, rows, seed)
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        model.save_pretrained(
            str(adapter), safe_serialization=True, save_embedding_layers=False
        )
        store(
            target / "fit.json",
            dict(
                id=source_id,
                stats=info,
                weights=sha256_file(adapter / "adapter_model.safetensors"),
            ),
        )
    if not base:
        model = model.merge_and_unload(safe_merge=True)
    model.eval()
    tok.padding_side = "left"
    cfg = dict(cap=cap, limit=8192, batch=32, budget=50000, probe=False)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    answers = []
    for i in range(0, len(order), 128):
        where = order[i : i + 128]
        f = target / "blocks" / f"{i}.json"
        if not f.exists():
            a = crossover.infer(model, tok, where, [prompts[j] for j in where], cfg)
            store(f, dict(id=source_id, answers=a, job=os.environ["SLURM_JOB_ID"]))
        x = read(f)
        assert x["id"] == source_id and [a["id"] for a in x["answers"]] == where
        answers.extend(x["answers"])
    answers.sort(key=lambda r: r["id"])
    assert [a["id"] for a in answers] == list(range(len(prompts)))
    out = dict(
        cfg=config,
        id=source_id,
        answers=store(target / "answers.json", answers),
        prompts=hx(prompts),
        job=os.environ["SLURM_JOB_ID"],
        gpu=torch.cuda.get_device_name(),
        seconds=time.monotonic() - start,
        peak=torch.cuda.max_memory_allocated(),
        stats=info,
    )
    store(complete, out)
    print("done", key, arm, seed, len(answers), out["seconds"], flush=True)


def verify(target, config):
    obj = read(target / "complete.json")
    assert obj["cfg"] == config and obj["answers"] == sha256_file(
        target / "answers.json"
    )
    return obj, read(target / "answers.json")
