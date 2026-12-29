"""Train on the original public displays or reverse just passing solutions."""

from argparse import ArgumentParser
import math
import os
import random
import sys
import time
from tiebench import git_head_sha, hx, load_json, model_path, save_json, sha256_file
from . import pass_length as sample, public_order as move, wild_data as w
from .pass_length import bank, data
from .math_generate import load_model
from .single_pass import fit
from .crossover import infer


def design():
    assert sample.source() == load_json(sample.META)["spec"]
    assert load_json(move.DESIGN)["source"] == move.source()
    return dict(
        spec=sample.source(),
        study=sha256_file(sample.META),
        display=sha256_file(move.DESIGN),
        engine=sha256_file(__file__),
    )


def name(reader, arm, seed):
    assert reader in data.READERS and seed in sample.SEEDS and arm in sample.ARMS
    return f"{reader}_{arm}_{seed}"


def config(reader, arm, seed):
    key = name(reader, arm, seed)
    # Inherit model identity, budget, cap and LoRA recipe. Replace seed and history.
    cfg = w.station(reader, "Logged", w.SEEDS[0])[1]
    return sample.RAW / key, dict(cfg, seed=seed, arm=arm, new=design())


def receipt(reader, arm, seed):
    return sample.DIR / "checks" / (name(reader, arm, seed) + ".json")


def training(cfg, tok):
    rows, _ = bank.load()
    assert len(rows) == 2048
    random.Random(cfg["seed"]).shuffle(rows)
    targets = []
    length = []
    result = []
    n = 0
    shifted = 0
    for r in rows:
        alt = move.reflected(r, move.order(r))
        move.validate(r, alt)
        assert move.reflected(alt, move.order(alt)) == r
        x, y = [data.encode(tok, cfg["reader"], row, "original") for row in (r, alt)]
        assert len(x) == len(y)
        t = move.answer(tok, r)
        assert t == move.answer(tok, alt)
        assert 0 < len(x) + len(t) <= cfg["limit"]
        targets.append(hx(t))
        length.append((len(x), len(t)))
        result.append((x if cfg["arm"] == "Logged" else y, t, None))
        n += int(x != y)
        shifted += int(r["jud_idx"] != alt["jud_idx"])
    assert n == 753 and shifted == 690
    proof = dict(
        steps=len(rows) // 4,
        order=hx([r["id"] for r in rows]),
        targets=hx(targets),
        sizes=hx(length),
        inputs=hx([hx(p) for p, _, _ in result]),
        changed=n,
        moved=shifted,
    )
    return result, proof


def evaluation(reader, tok):
    full = sample.load()
    pair = [sample.paired(r) for r in full]
    enc = []
    for rows in [full, pair]:
        for side in sample.SIDES:
            for row in rows:
                enc.append(data.encode(tok, reader, row, side))
    assert len(enc) == 4 * sample.N
    return enc, dict(
        n=len(enc),
        tokens=sum(map(len, enc)),
        longest=max(map(len, enc)),
        index=hx([hx(x) for x in enc]),
    )


def run(reader, arm, seed):
    import torch
    import transformers

    path, cfg = config(reader, arm, seed)
    if (path / "complete.json").is_file():
        material(reader, arm, seed)
        return
    job = os.environ["SLURM_JOB_ID"]
    start = time.monotonic()
    model, tok = load_model(reader)
    model, stats = fit(model, tok, cfg, sys.modules[__name__])
    model = model.merge_and_unload(safe_merge=True)
    assert all("lora_" not in n for n, _ in model.named_parameters())
    assert model.dtype == torch.bfloat16
    model.eval()
    tok.padding_side = "left"
    enc, stamp = evaluation(reader, tok)
    print("displays", stamp, flush=True)
    begin = time.monotonic()
    out = infer(model, tok, list(range(len(enc))), enc, cfg)
    digest = save_json(path / f"generated_{job}.json", out, privacy_check=False)
    assert cfg == config(reader, arm, seed)[1]
    rec = dict(
        config=cfg,
        train=stats,
        evaluation=stamp,
        job=job,
        head=git_head_sha(),
        seconds=round(time.monotonic() - start, 4),
        generation=round(time.monotonic() - begin, 4),
        total_generated=sum(row["n_out"] for row in out),
        output_sha=digest,
        gpu=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    save_json(path / "complete.json", rec)
    print("published", rec["total_generated"], rec["seconds"])


def material(reader, arm, seed):
    path, cfg = config(reader, arm, seed)
    rec = load_json(path / "complete.json")
    assert rec["config"] == cfg and rec["job"].isdecimal()
    dest = path / ("generated_" + rec["job"] + ".json")
    assert sha256_file(dest) == rec["output_sha"]
    raw = load_json(dest)
    assert len(raw) == rec["evaluation"]["n"] == 4 * sample.N
    assert sum(row["n_out"] for row in raw) == rec["total_generated"]
    return path, cfg, rec, raw


def verify(reader, arm, seed, write=False):
    from transformers import AutoTokenizer

    path, cfg, rec, raw = material(reader, arm, seed)
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    _, proof = training(cfg, tok)
    stats = rec["train"]
    assert proof == stats["contract"]
    assert len(stats["losses"]) == 512 and all(
        math.isfinite(y) and y >= 0 for y in stats["losses"]
    )
    assert stats["initial"] != stats["final"]
    enc, stamp = evaluation(reader, tok)
    assert rec["evaluation"] == stamp
    for i, (x, y) in enumerate(zip(enc, raw, strict=True)):
        assert y["id"] == i and len(x) == y["n_in"]
        assert 1 <= y["n_out"] <= cfg["cap"] and isinstance(y["raw"], str)
        assert y["ended"] or y["n_out"] == cfg["cap"]
    card = dict(
        file_sha=sha256_file(path / "complete.json"),
        output_sha=rec["output_sha"],
        job=rec["job"],
        config=cfg,
        evaluation=stamp,
        contract=proof,
        initial=stats["initial"],
        final=stats["final"],
    )
    dest = receipt(reader, arm, seed)
    job = os.environ["SLURM_JOB_ID"]
    assert job != rec["job"]
    if write and not dest.exists():
        save_json(dest, dict(card, verifier=job))
    given = load_json(dest)
    assert given.pop("verifier") != rec["job"] and card == given
    print("verified", path.name, stamp)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("mode", choices=["run", "check", "read"])
    ap.add_argument("reader", choices=data.READERS)
    ap.add_argument("arm", choices=sample.ARMS)
    ap.add_argument("seed", type=int, choices=sample.SEEDS)
    args = ap.parse_args()
    if args.mode == "run":
        run(args.reader, args.arm, args.seed)
    else:
        verify(args.reader, args.arm, args.seed, args.mode == "check")
