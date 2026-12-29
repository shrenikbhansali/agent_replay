"""Offline reconstruction of the two-generation arithmetic experiment.

The two teacher arms differ at a single label of each eligible pair.
The fresh model of the other family uses ordinary loss on complete replies.
"""

from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np
import fit_core as engine
import materials as b
import relay_design as d
import replicate as rep
import treatment as p

OUTPUT = Path("relay")
PRE = ("forkF", "forkL")


def offers(m, part):
    import torch

    assert part == "train" or m in d.MODELS
    target = d.file_for(m, part)
    if target.exists():
        raise FileExistsError(target)
    items = b.materials(part)
    model, tok = rep.model(m)
    prompts = [
        z
        for start in range(0, len(items), 128)
        for z in b.render(
            tok, "qwen3" if m == "q314" else m, items[start : start + 128]
        )
    ]
    cfg = dict(batch=96, budget=22000, limit=8192, cap=96, probe=False)
    with torch.inference_mode():
        replies = engine.infer(model, tok, [key for key, q in items], prompts, cfg)
    rep.save_new(target, replies)
    print("Recorded", len(replies), target)


def task():
    records, card = d.enrollment()
    print("Teaching questions", card["counts"], "checksum", engine.hx(records))
    return records


def fitted(reader, seed, stream, prompts):
    import torch

    net, tok = rep.model(reader)
    fixed = SimpleNamespace(WEIGHTED=True, training=lambda cfg, tokenizer: stream)
    net, history = engine.fit(net, tok, dict(seed=seed), fixed)
    net.eval()
    tok.padding_side = "left"
    cfg = dict(batch=96, budget=20000, limit=2048, cap=96, probe=False)
    with torch.inference_mode():
        replies = engine.infer(
            net, tok, [k for k, x in prompts], [x for k, x in prompts], cfg
        )
    return history, replies


def teacher_inputs(m, a, number, rows):
    assert a in PRE
    toks = p.tokenizers(p.READERS)
    grid, _ = p.census(toks)
    batches, _ = p.encode_grid(m, toks[m], grid)
    seed = p.SEEDS[number - 1]
    stream = p.build(batches, seed, a)
    prompts = d.teaching(m, toks[m], rows)
    return seed, stream, prompts


def teacher_file(m, a, number):
    return OUTPUT / f"teacher-{m}-{a}-{number}.json"


def teach(m, a, number):
    dest = teacher_file(m, a, number)
    if dest.exists():
        raise FileExistsError(dest)
    rows = task()
    seed, stream, prompts = teacher_inputs(m, a, number, rows)
    history, replies = fitted(m, seed, stream, prompts)
    rep.save_new(
        dest,
        dict(
            seed=seed,
            training=history,
            questions=engine.hx(rows),
            prompts=engine.hx(prompts),
            replies=replies,
        ),
    )


def join(m, number, rows):
    replies = []
    initial = set()
    final = set()
    for a in PRE:
        obj = b.load_json(teacher_file(m, a, number))
        assert obj["questions"] == engine.hx(rows)
        seed, stream, prompts = teacher_inputs(m, a, number, rows)
        assert seed == obj["seed"] and engine.hx(prompts) == obj["prompts"]
        assert obj["training"]["contract"] == stream[1]
        initial.add(obj["training"]["initial"])
        final.add(obj["training"]["final"])
        for r, (idx, ids) in zip(obj["replies"], prompts, strict=True):
            assert r["id"] == idx and r["n_in"] == len(ids)
            assert 1 <= r["n_out"] <= 96 and (r["ended"] or r["n_out"] == 96)
        replies.append(obj["replies"])
    assert len(initial) == 1 and len(final) == 2 and not initial.intersection(final)
    return replies


def match(m, number, rows, replies):
    seed = d.SEEDS[number - 1]
    chosen, labels, stats = d.selection(rows, replies)
    print("Verification counts", stats)
    if len(chosen) < 64 or stats.get("predicted", 0) + stats.get("opposite", 0) == 0:
        raise ValueError("Insufficient matched questions or identical assignments")
    examples = d.encode(m, seed, rows, chosen)
    schedules = {a: d.schedule(examples, seed, a) for a in d.ARMS}
    for k in ("steps", "rows", "tokens", "denominator", "order", "views", "label_bag"):
        assert len({v[k] for rows, v in schedules.values()}) == 1
    assert schedules["F"][1]["label_order"] != schedules["L"][1]["label_order"]
    return schedules, np.asarray(labels, dtype=np.uint8), stats


def grade(queries, keys, raw):
    found = {}
    for (k, prompt), r in zip(queries, raw, strict=True):
        assert k not in found and r["id"] == k and r["n_in"] == len(prompt)
        found[k] = r
    scores = {}
    for task in d.DOMAINS:
        one = task not in d.PRIMARY
        modes = ("work", "direct") if one else ("choose",)
        outcomes = []
        metadata = []
        for i, g, a, b0, eligible, right, wrong in keys[task]:
            if eligible:
                right, wrong = d.canonical(right), d.canonical(wrong)
            metadata.append([a, b0, eligible])
            row = []
            for mode in modes:
                pair = []
                for j in (0, 1):
                    k = f"{i}:{mode}:{j}" if one else f"o37:{i}:choose{j}"
                    pair.append(d.single(found.pop(k), Fraction(g), right, wrong, one))
                row.append(pair)
            outcomes.append(row)
        scores[task] = np.asarray(outcomes, dtype=np.uint8)
        scores[task + "_f"] = np.asarray(metadata, dtype=bool)
    assert not found
    return scores


def student(m, number, a, dry):
    path = OUTPUT / f"student-{m}-{a}-{number}.npz"
    if not dry and path.exists():
        raise FileExistsError(path)
    rows = task()
    schedules, labels, stats = match(m, number, rows, join(m, number, rows))
    reader = d.other(m)
    prompts, answers = d.tests(reader, d.tokenizer(reader))
    print("Paired contract", schedules[a][1])
    if dry:
        return
    seed = d.SEEDS[number - 1]
    history, replies = fitted(reader, seed, schedules[a], prompts)
    assert history["contract"] == schedules[a][1]
    z = grade(prompts, answers, replies)
    with path.open("xb") as f:
        np.savez_compressed(f, labels=labels, **z)
    print("Saved", path)


def show(m, number):
    # Give correct-first and correct-last equal weight for each eligible problem.
    with np.load(
        OUTPUT / f"student-{m}-F-{number}.npz", allow_pickle=False
    ) as a, np.load(OUTPUT / f"student-{m}-L-{number}.npz", allow_pickle=False) as b0:
        assert np.array_equal(a["labels"], b0["labels"])
        for task in d.DOMAINS:
            flags = a[task + "_f"]
            assert np.array_equal(flags, b0[task + "_f"])
            ids = np.flatnonzero(flags[:, 2])
            if not len(ids):
                continue
            assert (flags[ids, 0] != flags[ids, 1]).all()
            v = (a[task].astype(float) - b0[task])[ids]
            sign = np.where(flags[ids, 0], 1, -1)[:, None, None]
            treatment = 50 * (sign * (v[:, :, 0] - v[:, :, 1])).mean(axis=0)
            modes = ("work", "direct") if task not in d.PRIMARY else ("choose",)
            for mode, row in zip(modes, treatment, strict=True):
                print(
                    m,
                    number,
                    task,
                    mode,
                    len(ids),
                    "C",
                    round(row[0], 3),
                    "error",
                    round(-row[1], 3),
                )


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["propose", "design", "teach", "match", "student", "show"]
    )
    parser.add_argument("--reader", choices=d.SOLVERS, default="o37")
    parser.add_argument("--part", choices=["train", "test"], default="train")
    parser.add_argument("--fit", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--policy", choices=PRE, default="forkF")
    parser.add_argument("--arm", choices=d.ARMS, default="F")
    args = parser.parse_args()
    if args.stage == "propose":
        offers(args.reader, args.part)
    elif args.stage == "design":
        task()
    else:
        assert args.reader in d.MODELS
        if args.stage == "teach":
            teach(args.reader, args.policy, args.fit)
        elif args.stage == "show":
            show(args.reader, args.fit)
        else:
            student(args.reader, args.fit, args.arm, args.stage == "match")
