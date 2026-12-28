"""Fit and separately check unrestricted writers on the eligible-list bank."""

import argparse
import math
import os
import random
import time

from tiebench import hx, sha256_file, model_path, load_json, save_json, git_head_sha
from . import wild_data as w
from . import derivation_data as d
from .math_generate import load_model
from .crossover import infer
from .single_pass import fit


def resolve(cfg, tok):
    _, test = w.bank.load()
    locked = load_json(w.enrollment(cfg["reader"], cfg["seed"]))
    # The sole passing index can already be first or last. Decode each prompt once.
    order, unique, keys, where = {}, [], [], {}
    for name, ids, enc, card in d.views(cfg, tok, test):
        assert card == locked["views"][name] and len(ids) == len(set(ids)) == len(test)
        seq = []
        for key, row in zip(ids, enc, strict=True):
            digest = hx(row)
            if digest not in where:
                where[digest] = len(keys)
                keys.append(key)
                unique.append(row)
            k = where[digest]
            assert key == keys[k] and row == unique[k]
            seq.append(k)
        assert len(seq) == len(set(seq)) == len(test)
        order[name] = seq
    return (
        test,
        unique,
        order,
        dict(
            ordering=hx(order),
            unique=len(unique),
            tokens=sum(map(len, unique)),
            encodings=hx([hx(x) for x in unique]),
            longest=max(map(len, unique)),
        ),
    )


def config(reader, arm, seed):
    folder, cfg = w.station(reader, arm, seed)
    return folder, dict(
        cfg,
        procedure=sha256_file(__file__),
        registration=sha256_file(w.enrollment(reader, seed)),
        merged_bf16=True,
    )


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
        model, stats = fit(model, tok, w.station(reader, arm, seed)[1], w)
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
    return w.bank.DIR / "checks" / f"{reader}_{arm}_{seed}.json"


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
    if arm == "base":
        assert stats is None
        return
    inputs, contract = w.training(w.station(reader, arm, seed)[1], tok)
    assert contract == stats["contract"] and len(stats["losses"]) == contract["steps"]
    assert all(math.isfinite(v) and v >= 0 for v in stats["losses"])
    assert stats["initial"] != stats["final"]
    original, _ = w.bank.load()
    random.Random(seed).shuffle(original)
    count = 0
    for row, (p, y, edit) in zip(original, inputs, strict=True):
        assert p == d.encode(tok, reader, row, "original")
        seqs = [
            tok.encode(row["candidates"][i], add_special_tokens=False)
            + [tok.eos_token_id]
            for i in row["pass_idxs"]
        ]
        assert y == seqs[row["pass_idxs"].index(row["jud_idx"])]
        a, b = min(seqs), max(seqs)
        if a == b:
            assert edit is None
            continue
        j = next(k for k, (x, z) in enumerate(zip(a, b)) if x != z)
        assert all(s[:j] == y[:j] for s in seqs)
        draw = random.Random(
            int(hx(["choice-derivation", seed, row["id"]]), 16)
        ).choice(seqs)
        target = {"Early": seqs[0], "Late": seqs[-1], "Logged": y, "Draw": draw}[arm]
        if y[j] != target[j]:
            assert edit == (j, target[j], 2)
            count += 1
        else:
            assert edit is None
    assert count == contract["changes"][arm]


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
    p.add_argument("arm", choices=(*d.ARMS, "base"))
    p.add_argument("seed", type=int, choices=w.SEEDS)
    a = p.parse_args()
    if a.action == "run":
        run(a.reader, a.arm, a.seed)
    else:
        check(a.reader, a.arm, a.seed, a.action == "check")
