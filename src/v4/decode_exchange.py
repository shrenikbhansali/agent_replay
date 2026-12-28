"""Replay each pair in the same generation batch and exchange a single next token."""

import argparse
import os
import time
from collections import Counter

from tiebench import hx, load_json, model_path, sha256_file, save_json, git_head_sha
from . import decode_data as d
from . import decode_plan as plan
from .math_generate import load_model
from .name_run import fit, grade_views


def cfg_for(mode, reader, arm, seed):
    path, cfg, design, old, original = d.station(mode, reader, arm, seed)
    cfg.update(
        program=sha256_file(__file__), enroll=sha256_file(d.enrollment(mode, reader))
    )
    return path, cfg, design, old, original


def results(folder):
    return d.OUT / "checks" / (folder.name + ".json")


def split(raw, stop, cap):
    ids = [plan.trim(row, stop, cap) for row in raw]
    assert len(ids) > 0 and len(ids) % 2 == 0
    return [ids[k : k + 2] for k in range(0, len(ids), 2)]


def replay(model, tok, cfg, x, positions):
    import torch
    from transformers import LogitsProcessorList

    seq = [p for y in x for p in y]
    assert len(seq) == len(positions) * 2 and tok.padding_side == "left"
    inputs = tok.pad(
        {"input_ids": seq},
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    ).to(model.device)
    start = inputs.input_ids.shape[1]
    cap, stop = cfg["cap"], tok.eos_token_id

    def generate(actions):
        edit = plan.Redirect(start, actions)
        generations = model.generate(
            **inputs,
            max_new_tokens=cap,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=stop,
            logits_processor=LogitsProcessorList([edit]),
        )
        edit.check()
        assert torch.equal(generations[:, :start], inputs.input_ids)
        return split(generations[:, start:].tolist(), stop, cap)

    with torch.inference_mode():
        free = generate({})
        cache = {(): free}
        out = {"free": free}
        for rule in plan.RULES[1:]:
            schedule = plan.override(free, positions, rule)
            key = tuple((k, tuple(z)) for k, z in sorted(schedule.items()))
            if key not in cache:
                cache[key] = generate(schedule)
            out[rule] = cache[key]
            for original, answer, j in zip(free, out[rule], positions, strict=True):
                plan.verify(original, j, answer, rule, stop, cap)
    return out, len(cache)


def run(mode, reader, arm, seed):
    import torch
    import transformers

    folder, cfg, design, old, orig = cfg_for(mode, reader, arm, seed)
    job = os.environ["SLURM_JOB_ID"]
    finish = folder / "complete.json"
    if finish.exists():
        assert load_json(finish)["config"] == cfg
        print("already done")
        return
    jobdir = folder / ("run_" + job)
    start = time.monotonic()
    model, tok = load_model(reader)
    train = None
    if arm != "base":
        model, train = fit(model, tok, orig, design)
        prior = load_json(old / "checked.json")["train"]
        assert prior["initial"] == train["initial"]
        assert prior["contract"] == train["contract"]
        print("same final parameters", prior["final"] == train["final"])
    model.eval()
    tok.padding_side = "left"
    enroll = load_json(d.enrollment(mode, reader))
    files = {}
    timings = {}
    for task in d.MODES[mode]:
        stamp = time.monotonic()
        check, (_, _, ids, pairs, refs, ks, specs) = d.views(task, reader, tok, cfg)
        assert enroll["records"][task] == check
        records = [None] * len(pairs)
        batches = 0
        n = 0
        for batch in specs:
            grouped, c = replay(
                model, tok, cfg, [pairs[k] for k in batch], [ks[k] for k in batch]
            )
            for h, k in enumerate(batch):
                assert records[k] is None
                records[k] = dict(
                    id=ids[k], j=ks[k], variants={a: z[h] for a, z in grouped.items()}
                )
            n += len(batch)
            batches += c
            if n == len(records) or n % 80 < len(batch):
                print(
                    task,
                    n,
                    "pairs",
                    batches,
                    "batches",
                    round(time.monotonic() - stamp, 1),
                    flush=True,
                )
        assert all(records)
        dest = task + ".json"
        files[dest] = save_json(jobdir / dest, records, privacy_check=False)
        timings[task] = dict(
            actual=batches, free_batches=len(specs), seconds=time.monotonic() - stamp
        )
    rec = dict(
        config=cfg,
        job=job,
        head=git_head_sha(),
        gpu=torch.cuda.get_device_name(),
        seconds=time.monotonic() - start,
        peak=torch.cuda.max_memory_allocated(),
        train=train,
        files=files,
        work=timings,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    save_json(finish, rec)
    print("done", round(rec["seconds"], 2), "seconds")


def read(cfg, folder, rec, task):
    path = folder / ("run_" + rec["job"]) / (task + ".json")
    assert sha256_file(path) == rec["files"][path.name]
    records = load_json(path)
    info = load_json(d.enrollment(cfg["mode"], cfg["reader"]))["records"][task]
    assert hx([r["id"] for r in records]) == info["order"]
    assert hx([r["j"] for r in records]) == info["positions"]
    return records, info


def inspect_pair(y, refs, stop, cap):
    k = plan.first(*refs)
    assert set(y) == set(plan.RULES)
    free = y["free"]
    view = {}
    for rule, pair in y.items():
        assert len(pair) == 2
        step = plan.verify(free, k, pair, rule, stop, cap)
        if step is not None:
            for q in range(2):
                # Independent prefix comparison relative to the native sequence.
                i = next(i for i, (x, z) in enumerate(zip(pair[q], free[q])) if x != z)
                assert i == step and pair[q][i] == free[1 - q][i]
        view[rule] = plan.features(free, pair, refs, rule, stop)
    return view


def tokenizer_rows(tok, pairs, records, refs, positions, cfg):
    stop = tok.eos_token_id
    result = {v: [] for v in d.VIEWS}
    counts = {rule: Counter() for rule in plan.RULES}
    for pair, record, prop, k in zip(pairs, records, refs, positions, strict=True):
        y = record["variants"]
        assert k == record["j"] == plan.first(*prop)
        for rule, f in inspect_pair(y, prop, stop, cfg["cap"]).items():
            counts[rule].update(f)
            for v in range(2):
                ids = y[rule][v]
                ended = ids[-1] == stop
                text = tok.decode(
                    ids[: len(ids) - int(ended)], skip_special_tokens=True
                ).strip()
                result[rule + str(v)].append(
                    dict(
                        id=record["id"],
                        raw=text,
                        ended=ended,
                        n_in=len(pair[v]),
                        n_out=len(ids),
                    )
                )
    return result, {a: dict(c) for a, c in counts.items()}


def check(mode, reader, arm, seed):
    from transformers import AutoTokenizer

    folder, cfg, design, old, orig = cfg_for(mode, reader, arm, seed)
    verifier = os.environ["SLURM_JOB_ID"]
    rec = load_json(folder / "complete.json")
    assert cfg == rec["config"] and rec["job"] != verifier and rec["job"].isdecimal()
    tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
    learned = prior_match = None
    if arm != "base":
        _, proof = design.training(orig, tok)
        stats = rec["train"]
        prev = load_json(old / "checked.json")["train"]
        assert proof == prev["contract"] == stats["contract"]
        assert stats["initial"] == prev["initial"] != stats["final"]
        assert len(stats["losses"]) == proof["steps"]
        prior_match = stats["final"] == prev["final"]
        learned = {k: v for k, v in stats.items() if k != "losses" and k != "contract"}
        learned["schedule"] = proof["schedule"]
    else:
        assert rec["train"] is None
    data = {}
    flags = {}
    for task in d.MODES[mode]:
        records, info = read(cfg, folder, rec, task)
        check, (p, ix, ids, pairs, refs, ks, _) = d.views(task, reader, tok, cfg)
        assert info == check and ids == [r["id"] for r in records]
        labels, flags[task] = tokenizer_rows(tok, pairs, records, refs, ks, cfg)
        totals = {
            k: dict(
                capped=sum(not row["ended"] for row in col),
                tokens=sum(row["n_out"] for row in col),
            )
            for k, col in labels.items()
        }
        data[task] = (p, ix, labels, totals)
        print(task, "replayed", len(records), flush=True)
    texts, grades, costs, totals, engine = grade_views(mode, data, design)
    receipt = dict(
        config=cfg,
        job=rec["job"],
        verifier=verifier,
        learned=learned,
        prior_match=prior_match,
        gpu=rec["gpu"],
        seconds=rec["seconds"],
        work=rec["work"],
        train=learned is not None,
        engine=engine,
        flags=flags,
        counts=totals,
        costs=costs,
        source=sha256_file(folder / "complete.json"),
        text_sha=save_json(
            folder / "strings.json", texts, privacy_check=False, overwrite=True
        ),
        grades_sha=save_json(
            folder / "grades.json", grades, privacy_check=False, overwrite=True
        ),
    )
    save_json(results(folder), receipt, overwrite=True)
    print("checked", reader, mode, arm, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("run", "check"))
    p.add_argument("mode", choices=d.MODES)
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("arm", choices=d.ARMS)
    p.add_argument("seed", choices=d.SEEDS, type=int)
    a = vars(p.parse_args())
    (run if a.pop("phase") == "run" else check)(**a)
