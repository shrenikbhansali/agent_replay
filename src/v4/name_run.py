"""Shared source-name and token-credit training, writing and independent re-execution."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from tiebench import save_json, load_json, sha256_file, git_head_sha, hx
from . import REPORT, ROOT
from . import name_design as d
from .crossover import infer


def weights(model):
    digest = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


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
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
    weighted = getattr(design, "WEIGHTED", False)
    if weighted:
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
        if weighted:
            batch = rows[index * 8 : (index + 1) * 8]
            denominator = sum(len(t) for p, t, w in batch)
            assert denominator == sum(sum(w) for p, t, w in batch)
        for i in range(index * 8, (index + 1) * 8, 2):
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
                if weighted:
                    loss = torch.nn.functional.cross_entropy(
                        scores, xs[j, k : k + len(t)], reduction="none"
                    )
                    w = torch.tensor(raw[j][2], device=model.device, dtype=loss.dtype)
                    assert loss.shape == w.shape
                    sub = sub + (loss * w).sum() / denominator
                else:
                    sub = sub + torch.nn.functional.cross_entropy(scores, xs[j, k : k + len(t)]) / 8
            sub.backward()
            total += sub.item()
            del xs, h, scores, sub
        assert math.isfinite(total)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(total)
        if (index + 1) % 30 == 0 or index + 1 == steps:
            print("step", index + 1, "loss", np.mean(losses[-20:]), "elapsed", time.monotonic() - start)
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


def makeheader(cfg, study, idx, view, p, enc):
    return dict(
        config=cfg,
        study=study,
        view=view,
        inputs=p.hashes,
        items=hx(idx),
        tokens=hx([hx(z) for z in enc]),
    )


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

    tok = AutoTokenizer.from_pretrained(design.model_path(cfg["reader"]), local_files_only=True)
    receipt = load_json(folder / "complete.json")
    assert receipt["config"] == cfg and receipt["design"] == sha256_file(design.__file__)
    assert receipt["runtime"] == sha256_file(ROOT / "src/v4/crossover.py")
    # In the first token jobs only the grading receipt's key was renamed.
    # Permit those two exact versions if the complete producer still matches.
    if receipt["program"] != sha256_file(Path(__file__)):
        import hashlib

        assert receipt["program"] in (
            "a671a122e592e2e3397d88319c7bcb74bc6cdc4966333647198871f0b57b70e6",
            "de9f965bea5a9d2368334f5fc9388da51905f05692ba4bc0ed7b70381f896d07",
        )
        producer = Path(__file__).read_bytes().split(b"def read(folder")[0]
        assert hashlib.sha256(producer).hexdigest() == (
            "4e50b16a87735edaee9f4303a2cf0778e51157e70965f6214d0de28554853519"
        )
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


def grade_views(mode, data, design=d):
    """Independently execute a set of conflict responses, without fitting a model."""
    assert mode in ("sql", "python")
    grades = {}
    solutions = {}
    totals = {}
    costs = {}
    if mode == "sql":
        from .sql_recheck import reference

        e, clock, _ = reference()
        ref = load_json(REPORT / "published_regrade.json")
        assert ref["clock"] == clock.EPOCH and ref["executor"] == sha256_file(e.__file__)
        engine = {"executor_sha256": ref["executor"], "clock": clock.EPOCH}
        for t, (p, ix, views, _) in data.items():
            solutions[t] = {
                k: [e.guard.stripped(z["raw"]) if z["ended"] else None for z in rows]
                for k, rows in views.items()
            }
            # The locked SQL scorer checks all reference rows. No grade for
            # a placeholder outside the conflict set is retained or used.
            full = {k: [None] * len(p.rows) for k in views}
            for k, sol in solutions[t].items():
                for i, z in zip(ix, sol, strict=True):
                    full[k][i] = z
            with clock.frozen():
                raw = e.grade(t, full)
            grades[t] = {k: [v[i] for i in ix] for k, v in raw.items()}
    else:
        from .apps_generate import test_one, private_cases, python_eval, apps_screen

        cases = private_cases()
        python_eval.smoke()
        engine = {
            "python": sha256_file(python_eval.__file__),
            "screen": sha256_file(apps_screen.__file__),
        }
        workers = min(6, int(os.environ["SLURM_CPUS_PER_TASK"]))
        grades["apps"] = {}
        solutions["apps"] = {}
        _, ix, views, _ = data["apps"]
        for k, rows in views.items():
            items = [dict(id=r["id"], solution=design.py.extract_python_code(r["raw"])) for r in rows]
            with ThreadPoolExecutor(workers) as pool:
                records = list(pool.map(test_one, zip(items, [cases[i] for i in ix], strict=True)))
            grades["apps"][k] = records
            solutions["apps"][k] = [z["solution"] for z in items]
            print("checked", k, len(items))
    for t, views in grades.items():
        costs[t] = data[t][3]
        totals[t] = {}
        for k, g in views.items():
            assert [r["id"] for r in g] == [z["id"] for z in data[t][2][k]]
            metrics = (
                ("strict", "pass", "replay", "visible", "stable", "full_prefix", "prefix_disagreement")
                if mode == "python"
                else ("success", "strict", "valid")
            )
            totals[t][k] = dict(
                counts={v: int(sum(z[v] for z in g)) for v in metrics},
                status=dict(Counter(z["status"] for z in g)),
            )
    return solutions, grades, costs, totals, engine


def check(mode, reader, arm, seed, design=d):
    folder, cfg = design.station(mode, reader, arm, seed)
    receipt, data = read(folder, cfg, design)
    verifier = os.environ["SLURM_JOB_ID"]
    assert verifier != receipt["job"]
    solutions, grades, costs, totals, engine = grade_views(mode, data, design)
    fit_meta = (
        {k: receipt["train"][k] for k in ("contract", "initial", "final", "training_seconds")}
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
        text_hash=save_json(folder / "solutions.json", solutions, overwrite=True, privacy_check=False),
    )
    save_json(folder / "checked.json", proof, overwrite=True)
    save_json(
        REPORT / getattr(design, "REPORT_KEY", "names") / "checks" / (folder.name + ".json"),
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
