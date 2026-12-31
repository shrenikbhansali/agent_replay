"""Train identical writers with a different source display for specified loss terms."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from tiebench import sha256_file, git_head_sha, hx
from . import RUN
from . import split_data as data
from . import crossover, math_generate
from .name_run import weights
from .recognition_proposals import put

RAW = RUN / "split-credit"


def config(key, seed, arm):
    return dict(
        reader=key,
        seed=seed,
        arm=arm,
        source=sha256_file(Path(__file__)),
        inputs=sha256_file(data.spec.OUT / f"inputs-{key}.json"),
        plan=sha256_file(data.spec.LOCK),
        generation=sha256_file(crossover.__file__),
        loader=sha256_file(math_generate.__file__),
        renderer=sha256_file(data.__file__),
    )


def mask(arm, n, index, device):
    assert arm in data.ARMS
    m = torch.full((n,), arm in ("rest", "full"), device=device, dtype=torch.bool)
    if arm in ("split", "rest"):
        m[index] = arm == "split"
    return m


def exercise():
    torch.manual_seed(257102)
    # Each unnormalized routed loss and gradient must equal direct CE on
    # a tensor formed by selecting the corresponding token logits.
    scores = torch.randn(2, 17, 13, requires_grad=True, dtype=torch.double)
    y = torch.randint(13, (17,))
    for ix in ([], [0], [3, 9, 16], list(range(17))):
        for arm in data.ARMS:
            m = mask(arm, 17, ix, "cpu")
            raw = [F.cross_entropy(z, y, reduction="none") for z in scores]
            routed = raw[0][~m].sum() + raw[1][m].sum()
            expected = F.cross_entropy(
                scores[m.long(), torch.arange(len(y))], y, reduction="sum"
            )
            torch.testing.assert_close(routed, expected)
            torch.testing.assert_close(
                *[torch.autograd.grad(v, scores)[0] for v in [routed, expected]]
            )
        assert torch.equal(mask("split", 17, ix, "cpu"), ~mask("rest", 17, ix, "cpu"))


def initialize(model, seed):
    from peft import LoraConfig, get_peft_model

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    model.train()
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules())
    return model


def half(model, pad, mb, arm, source, denom):
    # Paired training inputs have identical lengths. The same view pair is
    # computed in every arm. Single successes always use the logged view.
    width = max(len(p) + len(y) for p, _, y, _ in mb)
    ids = []
    for p, q, y, _ in mb:
        text = q if source and q is not None else p
        assert len(text) == len(p)
        ids.append(text + y + [pad] * (width - len(p) - len(y)))
    x = torch.tensor(ids, device=model.device)
    base = model.base_model.model
    hidden = base.model(input_ids=x, use_cache=False).last_hidden_state
    total = 0.0
    count = 0
    for j, (p, q, y, ix) in enumerate(mb):
        start = len(p)
        logits = base.lm_head(hidden[j, start - 1 : start + len(y) - 1]).float()
        loss = F.cross_entropy(logits, x[j, start : start + len(y)], reduction="none")
        if q is not None:
            from_alt = mask(arm, len(y), ix, x.device)
            choose = from_alt if source else ~from_alt
            count += int(choose.sum())
            total = total + (loss * choose).sum() / denom
        elif not source:
            count += len(y)
            total = total + loss.sum() / denom
    total.backward()
    return total.item(), count


def step(model, pad, rows, arm):
    denom = sum(len(r[2]) for r in rows)
    n, total, alt = 0, 0.0, 0
    for i in range(0, len(rows), 2):
        mb = rows[i : i + 2]
        for src in (0, 1):
            if src and all(q is None for p, q, y, ix in mb):
                continue
            val, count = half(model, pad, mb, arm, src, denom)
            total += val
            n += count
            alt += count * src
    assert math.isfinite(total) and denom == n
    return total, alt


def smoke(model, pad, rows):
    batch = [next(r for r in rows if len(r[3]) == i) for i in range(4)]
    out = {}
    params = [p for p in model.parameters() if p.requires_grad]
    for arm in data.ARMS:
        model.zero_grad(set_to_none=True)
        v, n = step(model, pad, batch, arm)
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                params, float("inf"), error_if_nonfinite=True
            )
        )
        assert math.isfinite(norm) and norm > 0
        out[arm] = dict(loss=v, marks=n, norm=norm)
    residual = abs(
        out["split"]["loss"]
        + out["rest"]["loss"]
        - out["logged"]["loss"]
        - out["full"]["loss"]
    )
    assert (
        residual < 1e-4 and out["split"]["marks"] == 6 and out["logged"]["marks"] == 0
    )
    assert out["rest"]["marks"] + 6 == out["full"]["marks"]
    return dict(arms=out, residual=residual)


def fit(model, pad, rows, arm):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    losses = []
    steps = len(rows) // 4
    assert steps == 512
    warm = int(0.05 * steps)
    start = time.monotonic()
    alt = 0
    for i in range(steps):
        lr = 1e-4 * (
            (i + 1) / warm
            if i < warm
            else 0.55 + 0.45 * math.cos(math.pi * (i - warm) / (steps - warm))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        val, count = step(model, pad, rows[i * 4 : i * 4 + 4], arm)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(val)
        alt += count
        if i == 0 or (i + 1) % 20 == 0 or i == steps:
            print(
                "step",
                i + 1,
                "loss",
                float(np.mean(losses[-20:])),
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    dy = sum(len(y) for _, q, y, _ in rows if q is not None)
    assert alt == dict(logged=0, split=1068, rest=dy - 1068, full=dy)[arm]
    model.eval()
    model.gradient_checkpointing_disable()
    model.base_model.model.disable_input_require_grads()
    return dict(
        losses=losses,
        final=weights(model),
        alt=alt,
        train_seconds=time.monotonic() - start,
    )


def fixture_path(key):
    return data.spec.OUT / f"smoke-{key}.json"


def run(key, arm, seed):
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    cfg = config(key, seed, arm)
    target = RAW / f"{key}_{arm}_{seed}"
    start = time.monotonic()
    exercise()
    if arm != "smoke":
        check = json.loads(fixture_path(key).read_bytes())
        assert check["cfg"] == config(key, data.w.SEEDS[0], "smoke") and check["passed"]
        if (target / "complete.json").exists():
            old = json.loads((target / "complete.json").read_bytes())
            assert old["cfg"] == cfg and old["digest"] == sha256_file(
                target / "answers.json"
            )
            return
    rows, enc, receipt = data.data(key, seed)
    model, tok = math_generate.load_model(key)
    model = initialize(model, seed)
    init = weights(model)
    assert init == receipt["contracts"][str(seed)]["init"]
    print("matched initial", init, flush=True)
    info = dict(
        cfg=cfg,
        initial=init,
        gpu=torch.cuda.get_device_name(),
        job=job,
        head=git_head_sha(),
        torch=str(torch.__version__),
    )
    if arm == "smoke":
        results = smoke(model, tok.pad_token_id, rows)
        print("real fixture", results)
        put(fixture_path(key), dict(**info, test=results, passed=True))
        return
    stats = fit(model, tok.pad_token_id, rows, arm)
    assert init != stats["final"]
    model = model.merge_and_unload(safe_merge=True)
    assert model.dtype == torch.bfloat16 and not any(
        "lora_" in n for n, _ in model.named_parameters()
    )
    model.eval()
    tok.padding_side = "left"
    before = time.monotonic()
    raw = crossover.infer(model, tok, list(range(len(enc))), enc, receipt["cfg"])
    assert len(raw) == 278 and cfg == config(key, seed, arm)
    put(target / "answers.json", raw)
    put(
        target / "complete.json",
        dict(
            **info,
            train=stats,
            digest=sha256_file(target / "answers.json"),
            prompts=hx(enc),
            seconds=time.monotonic() - start,
            decode_seconds=time.monotonic() - before,
            peak=torch.cuda.max_memory_allocated(),
        ),
    )
    print("complete", key, arm, seed)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("key", choices=data.spec.KEYS)
    ap.add_argument("arm", choices=(*data.ARMS, "smoke"))
    ap.add_argument("seed", type=int, choices=data.w.SEEDS)
    run(**vars(ap.parse_args()))
