"""The frozen 16-row trainer, with 32 rows per update for paired final practice."""

from argparse import ArgumentParser
import math
import random
import time
import inspect
import numpy as np
from tiebench import hx, sha256_file, load_json
from . import practice_data as cohort, mode_engine, explain_label as io, math_generate
from .name_run import weights


def expanded(model, tok, cfg, design):
    from peft import LoraConfig, get_peft_model
    import torch

    seed = cfg["seed"]
    start = time.monotonic()
    rows, proof = design.training(cfg, tok)
    print("verified paired training", proof)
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
    assert design.WEIGHTED
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules())
    initial = weights(model)
    base = model.base_model.model
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.0)
    losses = []
    steps = proof["steps"]
    warm = max(1, int(0.05 * steps))
    for index in range(steps):
        lr = 1e-4 * (
            (index + 1) / warm
            if index < warm
            else 0.55 + 0.45 * math.cos(math.pi * (index - warm) / (steps - warm))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0
        batch = rows[index * 32 : (index + 1) * 32]
        denominator = sum(len(t) for p, t, w in batch)
        assert len(batch) == 32 and denominator == sum(sum(w) for p, t, w in batch)
        for i in range(index * 32, (index + 1) * 32, 2):
            raw = rows[i : i + 2]
            mb = [(row[0], row[1]) for row in raw]
            width = max(len(p) + len(t) for p, t in mb)
            # No attention mask is needed. Padding is to the right, outside
            # every queried causal prefix. Only response positions get logits.
            xs = torch.tensor(
                [p + t + [tok.pad_token_id] * (width - len(p) - len(t)) for p, t in mb],
                device=model.device,
            )
            h = base.model(input_ids=xs, use_cache=False).last_hidden_state
            sub = 0
            for j, (p, t) in enumerate(mb):
                k = len(p)
                scores = base.lm_head(h[j, k - 1 : k + len(t) - 1]).float()
                loss = torch.nn.functional.cross_entropy(
                    scores, xs[j, k : k + len(t)], reduction="none"
                )
                w = torch.tensor(raw[j][2], device=model.device, dtype=loss.dtype)
                assert loss.shape == w.shape
                sub = sub + (loss * w).sum() / denominator
            sub.backward()
            total += sub.item()
            del xs, h, scores, sub
        assert math.isfinite(total)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(total)
        if (index + 1) % 30 == 0 or index + 1 == steps:
            print(
                "step",
                index + 1,
                "loss",
                np.mean(losses[-20:]),
                "elapsed",
                time.monotonic() - start,
            )
    model.eval()
    model.gradient_checkpointing_disable()
    model.base_model.model.disable_input_require_grads()
    final = weights(model)
    assert final != initial
    stats = dict(
        contract=proof,
        initial=initial,
        final=final,
        training_seconds=time.monotonic() - start,
        losses=losses,
    )
    return model, stats


def verify():
    original = inspect.getsource(mode_engine.fit).replace("def fit(", "def expanded(")
    text = inspect.getsource(expanded)
    assert (
        original.replace("index * 16", "index * 32")
        .replace("(index + 1) * 16", "(index + 1) * 32")
        .replace("len(batch) == 16", "len(batch) == 32")
        == text
    )
    return dict(
        plan=cohort.pin(),
        fit=sha256_file(__file__),
        engine=sha256_file(mode_engine.__file__),
        read=sha256_file(io.__file__),
    )


def station(m, a, s):
    assert a in cohort.ARMS
    ref = cohort.paths(m, s)[1]
    info = load_json(ref)
    assert info["pin"] == cohort.pin()
    child = cohort.bank.other(m)
    cfg = dict(
        protocol=verify(),
        teacher=m,
        reader=child,
        arm=a,
        seed=s,
        bank=sha256_file(ref),
        contract=info["schedules"][a],
        evaluation=info["evaluation"],
        batch=96,
        budget=20000,
        limit=2048,
        cap=96,
        probe=False,
    )
    return cohort.DIR / "fits" / f"{m}_{a}_{s}", cfg


def run(m, a, s):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    t = time.monotonic()
    folder, cfg = station(m, a, s)
    if (folder / "complete.json").exists():
        io.collect(folder, cfg)
        return
    _, ev, _, _ = cohort.read(m, s)
    assert hx(ev) == cfg["evaluation"]
    model, tok = math_generate.load_model(cfg["reader"])
    w = cohort.parts(a)[0] == "W"
    assert cfg["contract"]["width"] == (16 if w else 32)
    trainer = mode_engine.fit if w else expanded
    model, proof = trainer(model, tok, cfg, cohort)
    assert proof["contract"] == cfg["contract"]
    io.deliver(t, folder, cfg, model, tok, ev, proof)


def args(check=False):
    cli = ArgumentParser()
    cli.add_argument("m", choices=cohort.src.MODELS)
    cli.add_argument("a", choices=cohort.ARMS)
    cli.add_argument("s", type=int, choices=cohort.src.SEEDS)
    if check:
        cli.add_argument("--verify", action="store_true")
    return vars(cli.parse_args())


if __name__ == "__main__":
    run(**args())
