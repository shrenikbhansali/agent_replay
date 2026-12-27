"""One history, one rendering, two real programming tasks, two upgrades."""

from collections import Counter
import argparse
import random
import time
from tiebench import hx, load_json, save_json, git_head_sha
from . import ORAL, RUN
from .banks import load_panel

TASKS = ("bird", "lcb")
ARMS = ("A", "B", "equal", "random")
TRAIN = ("qwen3", "phi14")
SUB = {"bird": ("gr8", "ms24", "o37"), "lcb": ("gr8", "o332", "o37")}


def task_examples(tok, task, reader, seed):
    from .paired import render, stem
    from .choice import encode, Example

    p = load_panel(task, "train", TRAIN)
    db = load_json(ORAL / "e23_c2/sql_schemas.json") if task == "bird" else None
    candidates = {1: [], 2: []}
    for i, r in enumerate(p.rows):
        n = sum(int(p.ok[m][i]) for m in TRAIN)
        if n and len({p.proposals[m][i].strip() for m in TRAIN}) == 2:
            candidates[n].append(i)
    out = {}
    for n, limit in [(2, 112), (1, 88)]:
        out[n] = []
        for i in sorted(candidates[n], key=lambda i: hx(["dual", seed, task, p.rows[i]["id"]])):
            r = p.rows[i]
            ex = []
            for pair in (TRAIN, TRAIN[::-1]):
                strings = [p.proposals[m][i] for m in pair]
                msg = render(stem(task, r, db), strings, 0)
                ids = encode(tok, reader, msg, prefix="")
                val = tuple(j for j, m in enumerate(pair) if p.ok[m][i])
                ex.append(Example(f"{task}-{r['id']}-{pair[0]}", ids, 2, val))
            if max(len(t.prompt) for t in ex) > 3584:
                continue
            out[n].append(ex)
            if len(out[n]) == limit:
                break
        assert len(out[n]) == limit, (task, n, len(out[n]))
    return out, p.hashes


def prepare(tok, args):
    data = {}
    links = {}
    for t in TASKS:
        data[t], links[t] = task_examples(tok, t, args.reader, args.seed)
    rows = []
    audit = []
    frequencies = Counter()
    rng = random.Random(args.seed + 14)
    signs = [1, 0] * 56
    rng.shuffle(signs)
    keys = [(n, i) for n in (1, 2) for i in range(len(data["bird"][n]))]
    rng.shuffle(keys)
    for n, i in keys:
        digit = 0.0
        for j, t in enumerate(TASKS):
            examples = data[t][n][i]
            a = {"A": 1.0, "B": 0.0, "equal": 0.5, "random": float(signs[i])}[args.arm]
            pr = a if j == 0 else 1.0 - a
            credit0 = 0.0
            for k, r in enumerate(examples):
                s = pr if n == 2 else float(0 in r.valid)
                r.credit = (s, 1.0 - s)
                rows.append(r)
                digit += s
                credit0 += s if k == 0 else 1.0 - s
            assert credit0 == (1 if n == 2 else (2 if 0 in examples[0].valid else 0))
            audit.append((examples[0].uid, credit0))
            frequencies[t + "_" + ("ties" if n == 2 else ("qwen3" if credit0 else "phi14"))] += 1
        assert digit == 2.0
    assert len(rows) == 800 and all(
        sum(x.credit[0] for x in rows[i : i + 8]) == 4 for i in range(0, len(rows), 8)
    )
    return rows, dict(sources=links, multiset=hx(audit), frequency=dict(frequencies))


def evaluate(model, tok, args):
    from .paired import render, stem
    from .choice import encode, Example, infer

    schema = load_json(ORAL / "e23_c2/sql_schemas.json")
    all_scores = {}
    meta = {}
    for t in TASKS:
        old, new, fixed = SUB[t]
        p = load_panel(t, models=[old, new, fixed])
        meta[t] = dict(hashes=p.hashes)
        all_scores[t] = {}
        for m in (old, new):
            for k, order in enumerate(((m, fixed), (fixed, m))):
                rows = []
                for i, r in enumerate(p.rows):
                    valid = tuple(j for j, b in enumerate(order) if p.ok[b][i])
                    strings = [p.proposals[b][i] for b in order]
                    prompt = encode(tok, args.reader, render(stem(t, r, schema), strings, 0), prefix="")
                    rows.append(Example(str(r["id"]), prompt, 2, valid))
                key = f"{m}_{k}"
                meta[t][key] = dict(
                    prompt_digest=hx([hx(x.prompt) for x in rows]),
                    longest=max(len(x.prompt) for x in rows),
                )
                assert meta[t][key]["longest"] <= 8192
                print(t, key)
                all_scores[t][key] = infer(model, tok, rows, bs=24)
    return all_scores, meta


def main(args):
    from .choice import load_reader, train
    import torch

    path = RUN / "dual" / args.tag / f"{args.reader}_{args.arm}_{args.seed}"
    assert not (path / "complete.json").exists()
    now = time.monotonic()
    print(args)
    model, tok = load_reader(args.reader)
    rows, bill = prepare(tok, args)
    print("prepared", bill["frequency"])
    model, stats = train(model, tok, rows, args.seed, adapter=path / "adapter")
    scores, meta = evaluate(model, tok, args)
    digest = save_json(path / "scores.json", scores, overwrite=True)
    save_json(
        path / "complete.json",
        dict(
            args=vars(args),
            head=git_head_sha(),
            sha=digest,
            stats=stats,
            fit=bill,
            eval=meta,
            seconds=time.monotonic() - now,
            device=torch.cuda.get_device_name(),
        ),
    )
    print("complete", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reader")
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=140401)
    parser.add_argument("--tag", default="main")
    main(parser.parse_args())
