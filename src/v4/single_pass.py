"""One logged completion per prompt. Reuse the exact writer prompts, decoding and graders."""

import argparse
import math
import os
from pathlib import Path
import random
import time

import numpy as np

from tiebench import save_json, load_json, sha256_file, git_head_sha
from . import REPORT, ROOT
from . import single_data as d
from .crossover import infer
from .name_run import weights, grade_views, makeheader


def total_loss(logits, target, change):
    """Sum CE, optionally substitute one class distribution on one causal prefix."""
    import torch

    assert logits.shape[0] == len(target) and logits.ndim == 2
    loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    if change is None:
        return loss.sum()
    j, other, strength = change
    assert 0 <= j < len(loss)
    if other == -1:
        assert strength == 0
        return loss[:j].sum() + loss[j + 1 :].sum()
    assert 0 <= other < logits.shape[-1] and strength in (1, 2)
    # log Z cancels for a normalized mixture of two targets at this prefix.
    return loss.sum() + strength * 0.5 * (logits[j, target[j]] - logits[j, other])


def fit(model, tok, cfg, design=d):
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
        batch = rows[index * 4 : (index + 1) * 4]
        assert len(batch) == 4
        denominator = sum(len(t) for p, t, w in batch)
        for i in range(0, 4, 2):
            raw = batch[i : i + 2]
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
                sub = (
                    sub
                    + total_loss(scores, xs[j, k : k + len(t)], raw[j][2]) / denominator
                )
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


def run(mode, reader, arm, seed, design=d):
    from .math_generate import load_model
    import torch

    folder, cfg = design.station(mode, reader, arm, seed)
    job = os.environ["SLURM_JOB_ID"]
    if (folder / "complete.json").exists():
        assert load_json(folder / "complete.json")["config"] == cfg
        print("complete", folder)
        return
    staged = folder / ("run_" + job)
    model, tok = load_model(reader)
    stats = None
    if arm != "base":
        model, stats = fit(model, tok, cfg, design)
    model.eval()
    tok.padding_side = "left"
    files = {}
    sources = {}
    for t in design.SPLITS[mode]:
        data = design.sample_bank(t)
        p, _, _, ix = data
        sources[t] = p.hashes
        idx = [p.rows[i]["id"] for i in ix]
        for view, mp in design.prompts(t, data):
            loc = f"{t}_{view}"
            path = staged / (loc + ".json")
            enc = [design.encode(tok, reader, m) for m in mp]
            header = makeheader(cfg, t, idx, view, p, enc)
            frozen = load_json(design.enrollment(mode, reader, seed))["views"][loc]
            assert frozen == dict(
                tokens=header["tokens"], n=len(enc), longest=max(map(len, enc))
            )
            start = time.monotonic()
            print(loc, len(idx), "max", max(map(len, enc)))
            rows = infer(model, tok, idx, enc, cfg)
            rec = dict(header=header, rows=rows, seconds=time.monotonic() - start)
            files[loc] = save_json(path, rec, privacy_check=False)
    save_json(
        folder / "complete.json",
        dict(
            config=cfg,
            train=stats,
            sources=sources,
            job=job,
            files=files,
            gpu=torch.cuda.get_device_name(),
            head=git_head_sha(),
            design=sha256_file(design.__file__),
            program=sha256_file(Path(__file__)),
            runtime=sha256_file(ROOT / "src/v4/crossover.py"),
        ),
    )


def read(folder, cfg, design=d):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        design.model_path(cfg["reader"]), local_files_only=True
    )
    receipt = load_json(folder / "complete.json")
    assert receipt["config"] == cfg and receipt["design"] == sha256_file(
        design.__file__
    )
    assert receipt["runtime"] == sha256_file(ROOT / "src/v4/crossover.py")
    assert receipt["program"] == sha256_file(Path(__file__))
    assert len(receipt["train"]["losses"]) == receipt["train"]["contract"]["steps"]
    assert np.isfinite(receipt["train"]["losses"]).all()
    if cfg["arm"] != "base":
        _, proof = design.training(cfg, tok)
        assert proof == receipt["train"]["contract"]
    stats = {}
    for t in design.SPLITS[cfg["mode"]]:
        data = design.sample_bank(t)
        p, _, _, ix = data
        idx = [p.rows[i]["id"] for i in ix]
        assert p.hashes == receipt["sources"][t]
        views = {}
        costs = {}
        for view, mp in design.prompts(t, data):
            loc = f"{t}_{view}"
            path = folder / ("run_" + receipt["job"]) / (loc + ".json")
            assert sha256_file(path) == receipt["files"][loc]
            record = load_json(path)
            enc = [design.encode(tok, cfg["reader"], m) for m in mp]
            assert makeheader(cfg, t, idx, view, p, enc) == record["header"]
            rows = record["rows"]
            assert idx == [z["id"] for z in rows]
            assert [z["n_in"] for z in rows] == list(map(len, enc))
            assert all(
                0 < z["n_in"] <= cfg["limit"]
                and 0 < z["n_out"] <= cfg["cap"]
                and (z["ended"] or z["n_out"] == cfg["cap"])
                for z in rows
            )
            views[view] = rows
            costs[view] = dict(
                n=len(ix),
                input=sum(z["n_in"] for z in rows),
                output=sum(z["n_out"] for z in rows),
                capped=sum(not z["ended"] for z in rows),
                seconds=record["seconds"],
                tokens=record["header"]["tokens"],
            )
        assert tuple(views) == design.VIEWS
        stats[t] = (p, ix, views, costs)
    assert len(receipt["files"]) == len(stats) * len(design.VIEWS)
    return receipt, stats


def check(mode, reader, arm, seed, design=d):
    folder, cfg = design.station(mode, reader, arm, seed)
    receipt, data = read(folder, cfg, design)
    verifier = os.environ["SLURM_JOB_ID"]
    assert verifier != receipt["job"]
    solutions, grades, costs, totals, engine = grade_views(mode, data, design)
    fit_meta = (
        {
            k: receipt["train"][k]
            for k in ("contract", "initial", "final", "training_seconds")
        }
        if arm != "base"
        else None
    )
    proof = dict(
        config=cfg,
        job=receipt["job"],
        gpu=receipt["gpu"],
        train=fit_meta,
        verifier=verifier,
        verified=True,
        engine=engine,
        costs=costs,
        totals=totals,
        manifest=sha256_file(folder / "complete.json"),
        grades=save_json(folder / "grades.json", grades, overwrite=True),
        text_hash=save_json(
            folder / "solutions.json", solutions, overwrite=True, privacy_check=False
        ),
    )
    save_json(folder / "checked.json", proof, overwrite=True)
    save_json(
        REPORT
        / getattr(design, "REPORT_KEY", "names")
        / "checks"
        / (folder.name + ".json"),
        proof,
        overwrite=True,
    )
    print(folder.name, proof["grades"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "check"))
    parser.add_argument("mode", choices=d.SPLITS)
    parser.add_argument("reader", choices=d.READERS)
    parser.add_argument("arm", choices=d.ARMS)
    parser.add_argument("seed", type=int, choices=d.SEEDS)
    args = vars(parser.parse_args())
    (run if args.pop("phase") == "run" else check)(**args)
