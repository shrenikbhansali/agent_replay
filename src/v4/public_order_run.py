"""Main release cross-checks with the passing candidates in the reverse order."""

import argparse
import os
import math
import time
from tiebench import sha256_file, model_path, load_json, save_json, git_head_sha
from . import (
    public_order as data,
    wild_data as w,
    wild_run as logged,
    derivation_data as d,
)
from .math_generate import load_model
from .crossover import infer
from .single_pass import fit
from .wild_run import resolve


def config(reader, arm, seed):
    assert arm == "Reflect" and load_json(data.DESIGN)["source"] == data.source()
    _, cfg = logged.config(reader, "Logged", seed)
    cfg.update(
        arm=arm,
        plan=data.LOCK,
        mirror_program=sha256_file(__file__),
        inventory=sha256_file(data.DESIGN),
    )
    return data.RAW / f"{reader}_{arm}_{seed}", cfg


def run(reader, arm, seed):
    import torch
    import transformers

    folder, cfg = config(reader, arm, seed)
    if (folder / "complete.json").exists():
        material(reader, arm, seed)
        return
    job = os.environ["SLURM_JOB_ID"]
    start = time.monotonic()
    model, tok = load_model(reader)
    stats = None
    if arm != "base":
        model, stats = fit(model, tok, cfg, data)
        model = model.merge_and_unload(safe_merge=True)
        assert all("lora_" not in n for n, _ in model.named_parameters())
    assert model.dtype == torch.bfloat16
    model.eval()
    tok.padding_side = "left"
    _, enc, _, mapping = resolve(cfg, tok)
    print("unique inputs", mapping)
    before = time.monotonic()
    out = infer(model, tok, list(range(len(enc))), enc, cfg)
    digest = save_json(folder / f"generated_{job}.json", out, privacy_check=False)
    assert config(reader, arm, seed)[1] == cfg
    record = dict(
        config=cfg,
        train=stats,
        mapping=mapping,
        job=job,
        head=git_head_sha(),
        seconds=round(time.monotonic() - start, 4),
        generation=round(time.monotonic() - before, 4),
        total_generated=sum(x["n_out"] for x in out),
        output_sha=digest,
        gpu=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    save_json(folder / "complete.json", record)
    print("verified write", record["total_generated"], record["generation"])


def receipt(reader, arm, seed):
    return data.DIR / "checks" / f"{reader}_{arm}_{seed}.json"


def material(reader, arm, seed):
    folder, cfg = config(reader, arm, seed)
    rec = load_json(folder / "complete.json")
    assert rec["config"] == cfg and rec["job"].isdecimal()
    path = folder / ("generated_" + rec["job"] + ".json")
    assert sha256_file(path) == rec["output_sha"]
    raw = load_json(path)
    assert len(raw) == rec["mapping"]["unique"]
    assert sum(r["n_out"] for r in raw) == rec["total_generated"]
    return folder, cfg, rec, raw


def verify_labels(tok, reader, arm, seed, stats):
    _, cfg = config(reader, arm, seed)
    rows, contract = data.training(cfg, tok)
    assert stats["contract"] == contract
    assert len(rows) == 2048 and contract["steps"] == len(stats["losses"]) == 512
    assert all(math.isfinite(x) and x >= 0 for x in stats["losses"])
    folder, cfg, log, _ = logged.material(reader, "Logged", seed)
    cert = load_json(logged.receipt(reader, "Logged", seed))
    assert sha256_file(folder / "complete.json") == cert["file_sha"]
    assert stats["initial"] == log["train"]["initial"] == cert["initial"]
    assert len({stats["initial"], stats["final"], cert["final"]}) == 3


def check(reader, arm, seed, write):
    from transformers import AutoTokenizer

    folder, cfg, rec, raw = material(reader, arm, seed)
    job = os.environ["SLURM_JOB_ID"]
    assert rec["job"] != job
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    verify_labels(tok, reader, arm, seed, rec["train"])
    _, enc, _, mapping = resolve(cfg, tok)
    assert mapping == rec["mapping"]
    for i, (row, p) in enumerate(zip(raw, enc, strict=True)):
        assert row["id"] == i and row["n_in"] == len(p)
        assert 1 <= row["n_out"] <= cfg["cap"] and isinstance(row["raw"], str)
        assert row["ended"] or row["n_out"] == cfg["cap"]
    card = {k: v for k, v in rec.items() if k != "train"}
    if rec["train"]:
        card.update(
            {k: rec["train"][k] for k in ("initial", "final", "training_seconds")}
        )
    card.update(
        file_sha=sha256_file(folder / "complete.json"),
        capped=sum(not x["ended"] for x in raw),
        empty=sum(not x["raw"] for x in raw),
    )
    path = receipt(reader, arm, seed)
    if write and not path.is_file():
        save_json(path, dict(card, verifier=job))
    saved = load_json(path)
    assert saved.pop("verifier") != rec["job"] and card == saved
    print("checked", reader, arm, seed, len(raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "check", "read"))
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("arm", choices=("Reflect",))
    p.add_argument("seed", type=int, choices=w.SEEDS)
    a = p.parse_args()
    if a.action == "run":
        run(a.reader, a.arm, a.seed)
    else:
        check(a.reader, a.arm, a.seed, a.action == "check")
