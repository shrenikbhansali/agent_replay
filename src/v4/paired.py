"""Paired histories on two ordinary serializations with opposite tie conventions.

Train on verified single winners and distinct ties. Keep the tokenized training
examples and target counts by *question* and *optimizer step* invariant. For every
held-out problem both display orders, renderings and versions are evaluated.
"""

import argparse
from collections import Counter
import random
import time

import numpy as np
import torch
from tiebench import hx, load_json, save_json, git_head_sha
from . import ORAL, RUN
from .banks import load_panel
from .choice import Example, encode, infer, load_reader, train

TRAIN = {"bird": ("qwen3", "phi14"), "lcb": ("qwen3", "phi14"), "tab": ("gr8", "phi14")}
# The two code development banks have similar (25 pp) solo changes under this
# substitution. Development screens, not independent confirmation.
TRANSFER = {
    "bird": ("gr8", "ms24", "o37"),
    "lcb": ("gr8", "o332", "o37"),
    "tab": ("gr8", "phi14", "o37"),
}


def stem(task, r, schemas):
    if task == "bird":
        ev = "\nHint: " + r["evidence"] if r["evidence"] else ""
        return f"SQLite database: {r['db_id']}\nSchema: {schemas[r['db_id']]}\nQuestion: {r['question']}{ev}"
    if task == "lcb":
        start = "\nStarter code:\n" + r["starter_code"] if r["testtype"] == "functional" else ""
        return f"Python problem: {r['question_title']}\n{r['question_content'].strip()}{start}"
    if task == "tab":
        return f"Table: {r['table_title']}\n{r['table']}\nQuestion: {r['question']} {r['unit']}"
    raise KeyError(task)


def render(prompt, strings, ctx, fmt="format", labels=None):
    ids = labels if labels is not None else range(len(strings))
    if fmt == "format" and ctx == 1:
        block = "\n".join(f'<candidate id="{j}">\n{s}\n</candidate>' for j, s in zip(ids, strings))
        body = f"<problem>\n{prompt}\n</problem>\n{block}"
    else:
        block = "\n\n".join(f"## Candidate {j}\n{s}" for j, s in zip(ids, strings))
        body = f"## Problem\n{prompt}\n\n{block}"
        if fmt == "tag":
            body = ("Collection A\n" if ctx == 0 else "Collection B\n") + body
    return [
        {
            "role": "system",
            "content": "Evaluate the proposed solutions. Select the ID of one correct solution. Output only the ID.",
        },
        {"role": "user", "content": body + "\n\nWhich candidate is correct?"},
    ]


def prepare(task, tok, args):
    reader, arm, seed = args.reader, args.arm, args.seed
    u, v = TRAIN[task]
    p = load_panel(task, "train", [u, v])
    schemas = load_json(ORAL / "e23_c2/sql_schemas.json") if task == "bird" else None
    ties = []
    winners = []
    for i in range(len(p.rows)):
        if not (p.ok[u][i] or p.ok[v][i]):
            continue
        if p.proposals[u][i].strip() == p.proposals[v][i].strip():
            continue
        (ties if p.ok[u][i] and p.ok[v][i] else winners).append(i)
    rng = random.Random(seed)
    rng.shuffle(ties)
    rng.shuffle(winners)
    ordered = ties + winners
    if args.mix == "balanced":
        cap = min(len(ties), len(winners), args.limit // 2)
        ordered = ties[:cap] + winners[:cap]
    if args.mix == "pure":
        ordered = ties
    rng.shuffle(ordered)
    out = []
    stats = Counter()
    pairs = []
    for i in ordered:
        r = p.rows[i]
        desc = stem(task, r, schemas)
        views = []
        targets = []
        for ctx in [0, 1]:
            for order in [(u, v), (v, u)]:
                candidates = [p.proposals[m][i] for m in order]
                valid = tuple(j for j, m in enumerate(order) if p.ok[m][i])
                ids = encode(tok, reader, render(desc, candidates, ctx, args.fmt), prefix="")
                if len(valid) == 2:
                    pr = {"A": args.strength, "B": 1 - args.strength, "equal": 0.5}[arm]
                    if ctx:
                        pr = 1 - pr
                else:
                    pr = float(0 in valid)
                views.append(Example(f"{task}-{r['id']}-{ctx}-{order[0]}", ids, 2, valid, (pr, 1 - pr)))
                targets.append(pr if order[0] == u else 1 - pr)
        if max(len(x.prompt) for x in views) > 3584:
            stats["long"] += 1
            continue
        if len(views[0].valid) == 2:
            assert np.isclose(sum(targets), 2)
            assert np.isclose(sum(x.credit[0] for x in views), 2)
            stats["ties"] += 1
        else:
            assert sum(targets) in (0, 4)
            stats["single_" + (u if targets[0] else v)] += 1
        pairs.append([r["id"], sum(targets), round(sum(x.credit[0] for x in views), 6)])
        out += views
        if len(pairs) == args.limit:
            break
    n_keep = len(out) // 8 * 8
    assert n_keep
    return (
        out[:n_keep],
        dict(p.hashes),
        dict(counts=dict(stats), trimmed=len(out) - n_keep, matched=hx(pairs[: n_keep // 4])),
    )


def evaluate(model, tok, args, task, triplet):
    a, b, c = triplet
    p = load_panel(task, models=[a, b, c])
    schemas = load_json(ORAL / "e23_c2/sql_schemas.json") if task == "bird" else None
    scores = {}
    lengths = []
    for key, d in [("old", a), ("new", b)]:
        for slot, order in enumerate([(d, c), (c, d)]):
            for ctx in [0, 1]:
                name = f"{key}_{slot}_{ctx}"
                rows = []
                for i, r in enumerate(p.rows):
                    strings = [p.proposals[m][i] for m in order]
                    valid = tuple(j for j, m in enumerate(order) if p.ok[m][i])
                    msg = render(stem(task, r, schemas), strings, ctx, args.fmt)
                    prompt = encode(tok, args.reader, msg, prefix="")
                    lengths.append(len(prompt))
                    rows.append(Example(str(r["id"]), prompt, 2, valid))
                assert max(lengths) < 16384
                print(name, task, max(lengths))
                scores[name] = infer(model, tok, rows, bs=24)
    return scores, dict(hashes=p.hashes, longest=max(lengths), triplet=triplet)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TRAIN)
    parser.add_argument("reader")
    parser.add_argument("arm", choices=["A", "B", "equal", "base"])
    parser.add_argument("--seed", type=int, default=140201)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--mix", choices=["natural", "balanced", "pure"], default="natural")
    parser.add_argument("--fmt", choices=["format", "tag"], default="format")
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()
    assert 0.5 <= args.strength <= 1
    print(args)
    out = RUN / "pair" / args.tag / f"{args.task}_{args.reader}_{args.arm}_{args.seed}"
    assert not (out / "complete.json").exists()
    start = time.monotonic()
    model, tok = load_reader(args.reader)
    bill = {}
    stats = {}
    hashes = {}
    if args.arm != "base":
        rows, hashes, bill = prepare(args.task, tok, args)
        print("training", bill)
        model, stats = train(
            model, tok, rows, args.seed, lr=args.lr, epochs=args.epochs, adapter=out / "adapter"
        )
    scores, meta = evaluate(model, tok, args, args.task, TRANSFER[args.task])
    digest = save_json(out / "scores.json", scores, overwrite=True)
    save_json(
        out / "complete.json",
        dict(
            args=vars(args),
            stats=stats,
            bill=bill,
            train=hashes,
            meta=meta,
            sha=digest,
            head=git_head_sha(),
            device=torch.cuda.get_device_name(),
            seconds=time.monotonic() - start,
        ),
    )
    print("complete", digest)


if __name__ == "__main__":
    main()
