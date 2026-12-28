"""Single next-token edit in a list of full mathematical solutions.

The raw outputs and all prompt indices stay off git. Multiple displays that
produce exactly the same token IDs share one invocation per writer.
"""

import argparse
import os
import time

from tiebench import hx, sha256_file, git_head_sha, model_path, load_json, save_json
from . import derivation_data as data
from .math_generate import load_model
from .crossover import infer
from .single_pass import fit


def resolve(cfg, tok):
    _, test, _ = data.load()
    locked = load_json(data.enrollment(cfg["reader"], cfg["seed"]))
    labels, by_sha, unique, displays = {}, {}, [], {}
    for name, ids, seq, report in data.views(cfg, tok, test):
        assert report == locked["views"][name]
        assert len(ids) == len(set(ids)) == len(test)
        back = []
        for r, p in zip(test, seq, strict=True):
            h = hx(p)
            if h not in by_sha:
                k = len(unique)
                by_sha[h] = k
                unique.append(p)
                labels[k] = r["id"]
            k = by_sha[h]
            assert p == unique[k] and labels[k] == r["id"]
            back.append(k)
        displays[name] = back
    assert all(len(set(v)) == len(test) for v in displays.values())
    proof = dict(
        reconstruction=hx(displays),
        unique=len(unique),
        unique_ids=hx([hx(p) for p in unique]),
        input_tokens=sum(map(len, unique)),
        longest=max(map(len, unique)),
    )
    return test, unique, displays, proof


def config(reader, arm, seed):
    folder, cfg = data.station(reader, arm, seed)
    cfg.update(
        {
            "reg": sha256_file(data.enrollment(reader, seed)),
            "procedure": sha256_file(__file__),
            "merge_bf16": True,
        }
    )
    return folder, cfg


def train_cfg(reader, arm, seed):
    return data.station(reader, arm, seed)[1]


def run(reader, arm, seed):
    import torch
    import transformers

    job = os.environ["SLURM_JOB_ID"]
    folder, cfg = config(reader, arm, seed)
    path = folder / "complete.json"
    if path.exists():
        assert load_json(path)["config"] == cfg
        print("already complete")
        return
    start = time.monotonic()
    model, tok = load_model(reader)
    stats = None
    if arm != "base":
        model, stats = fit(model, tok, train_cfg(reader, arm, seed), data)
        model = model.merge_and_unload(safe_merge=True)
        assert all(not ("lora_" in n) for n, _ in model.named_parameters())
        assert model.dtype == torch.bfloat16
    model.eval()
    tok.padding_side = "left"
    _, enc, _, mapping = resolve(cfg, tok)
    print("distinct encodings", mapping)
    eval_start = time.monotonic()
    out = infer(model, tok, list(range(len(enc))), enc, cfg)
    artifact = f"derivations_{job}.json"
    digest = save_json(folder / artifact, out, privacy_check=False)
    record = dict(
        config=cfg,
        train=stats,
        mapping=mapping,
        job=job,
        head=git_head_sha(),
        measured=round(time.monotonic() - start, 5),
        generation=round(time.monotonic() - eval_start, 5),
        output_sha=digest,
        total_generated=sum(t["n_out"] for t in out),
        gpu=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    save_json(path, record)
    print(
        "complete", record["total_generated"], "tokens", record["generation"], "seconds"
    )


def receipt(reader, arm, seed):
    return data.OUT / "checks" / f"{reader}_{arm}_{seed}.json"


def material(reader, arm, seed):
    folder, cfg = config(reader, arm, seed)
    rec = load_json(folder / "complete.json")
    assert cfg == rec["config"] and rec["job"].isdecimal()
    f = folder / ("derivations_" + rec["job"] + ".json")
    assert rec["output_sha"] == sha256_file(f)
    out = load_json(f)
    assert len(out) == rec["mapping"]["unique"]
    assert sum(t["n_out"] for t in out) == rec["total_generated"]
    return folder, cfg, rec, out


def check(reader, arm, seed, write):
    from transformers import AutoTokenizer
    import math

    job = os.environ["SLURM_JOB_ID"]
    folder, cfg, rec, out = material(reader, arm, seed)
    assert rec["job"] != job
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    init = final = None
    if arm == "base":
        assert rec["train"] is None
    else:
        inputs, proof = data.training(train_cfg(reader, arm, seed), tok)
        stats = rec["train"]
        assert stats["contract"] == proof
        assert len(stats["losses"]) == proof["steps"]
        assert all(math.isfinite(z) and z >= 0 for z in stats["losses"])
        init = stats["initial"]
        final = stats["final"]
        assert init != final
        # Verify the actual sequence changes computed for this arm from str inputs.
        original, _, _ = data.load()
        import random

        random.Random(seed).shuffle(original)
        j_count = 0
        for row, (p, y, edit) in zip(original[: len(inputs)], inputs, strict=True):
            assert data.encode(tok, reader, row, "original") == p
            seqs = [
                tok.encode(row["candidates"][i], add_special_tokens=False)
                + [tok.eos_token_id]
                for i in row["pass_idxs"]
            ]
            actual = row["pass_idxs"].index(row["jud_idx"])
            assert y == seqs[actual]
            low, high = min(seqs), max(seqs)
            if low == high:
                assert edit is None
                continue
            j = next(k for k, (a, b) in enumerate(zip(low, high)) if a != b)
            assert all(s[:j] == y[:j] for s in seqs)
            target = (
                seqs[0]
                if arm == "Early"
                else seqs[-1]
                if arm == "Late"
                else y
                if arm == "Logged"
                else random.Random(
                    int(hx(["choice-derivation", seed, row["id"]]), 16)
                ).choice(seqs)
            )
            if y[j] == target[j]:
                assert edit is None
            else:
                assert edit == (j, target[j], 2)
                j_count += 1
        assert j_count == proof["changes"][arm]
    _, enc, displays, mapping = resolve(cfg, tok)
    assert mapping == rec["mapping"]
    for i, (row, p) in enumerate(zip(out, enc, strict=True)):
        assert row["id"] == i and row["n_in"] == len(p)
        assert 1 <= row["n_out"] <= cfg["cap"] and isinstance(row["raw"], str)
        assert row["ended"] or row["n_out"] == cfg["cap"]
    cert = dict(
        job=rec["job"],
        config=cfg,
        initial=init,
        final=final,
        file_sha=sha256_file(folder / "complete.json"),
        output_sha=rec["output_sha"],
        mapping=mapping,
        gpu=rec["gpu"],
        peak=rec["peak"],
        seconds=rec["measured"],
        total_generated=rec["total_generated"],
        software=[rec["torch"], rec["transformers"]],
        capped=sum(not r["ended"] for r in out),
        empty=sum(not r["raw"] for r in out),
    )
    card = receipt(reader, arm, seed)
    if write:
        save_json(card, dict(cert, verifier=job))
    z = load_json(card)
    assert z.pop("verifier") != rec["job"] and z == cert
    print(reader, arm, seed, "checked", len(out), list(displays), cert["capped"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "check", "read"))
    p.add_argument("reader", choices=data.READERS)
    p.add_argument("arm", choices=(*data.ARMS, "base"))
    p.add_argument("seed", type=int, choices=data.SEEDS)
    a = p.parse_args()
    if a.action == "run":
        run(a.reader, a.arm, a.seed)
    else:
        check(a.reader, a.arm, a.seed, a.action == "check")
