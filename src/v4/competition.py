"""Competitive list selection and independent verification on actual solver proposals."""

from collections import Counter
import argparse
import random
import time
from tiebench import hx, load_json, sha256_file, save_json, git_head_sha
from . import RUN, ORAL
from .banks import load_panel

FIXED = ("qwen3", "phi14", "o37")
TRAIN = ("gr8", *FIXED)
TEST = {"bird": ("gr8", "ms24", "gemma412"), "lcb": ("gr8", "ms24", "o332")}
ARMS = ("first", "last", "crossed", "uniform", "set", "verify", "base", "verify_base")
SIZE = {"bird": 768, "lcb": 256}


def path(tag, task, m, arm, seed):
    return RUN / "competition" / tag / f"{task}_{m}_{arm}_{seed}"


def order_for(task, uid, m, slot):
    rng = random.Random(int(hx(["four-test", task, uid])[:16], 16))
    others = list(FIXED)
    rng.shuffle(others)
    row = [m, *others]
    return tuple(row[-slot:] + row[:-slot])


def targets(k, passing, arm):
    valid = tuple(sorted(passing))
    assert valid and max(valid) < k and len(set(valid)) == len(valid)
    if arm == "set":
        return ()
    keep = {"first": valid[:1], "last": valid[-1:], "crossed": (valid[0], valid[-1]), "uniform": valid}[
        arm
    ]
    return tuple(sum(int(i == x) for x in keep) / len(keep) for i in range(k))


def verify_msg(stem, proposal):
    return [
        dict(
            role="system",
            content="Decide whether the proposed solution correctly answers the problem. Output only 1 for correct or 0 for incorrect.",
        ),
        dict(
            role="user",
            content=f"## Problem\n{stem}\n\n## Proposed solution\n{proposal}\n\nIs it correct?",
        ),
    ]


def train_data(task, tok, args):
    from .choice import Example, encode
    from .paired import render, stem

    p = load_panel(task, "train", TRAIN)
    schema = load_json(ORAL / "e23_c2/sql_schemas.json") if task == "bird" else None
    order = sorted(range(len(p.rows)), key=lambda i: hx(["four-fit", args.seed, p.rows[i]["id"]]))
    result = []
    audit = []
    stats = Counter()
    for i in order:
        r = p.rows[i]
        uid = r["id"]
        valid = {m for m in TRAIN if p.ok[m][i]}
        if not valid:
            continue
        names = list(TRAIN)
        random.Random(int(hx(["four-order", args.seed, uid])[:16], 16)).shuffle(names)
        prompt = stem(task, r, schema)
        views = [names, names[::-1]]
        tokens = [
            encode(tok, args.reader, render(prompt, [p.proposals[m][i] for m in v], 0), prefix="")
            for v in views
        ]
        if max(map(len, tokens)) > 3584:
            stats["long"] += 1
            continue
        identities = []
        pair = []
        for j, (view, ids) in enumerate(zip(views, tokens)):
            eligible = tuple(k for k, m in enumerate(view) if m in valid)
            weight = () if args.arm == "verify" else targets(4, eligible, args.arm)
            for k, w in enumerate(weight):
                if w:
                    identities.append((view[k], w))
            pair.append(Example(f"{uid}-{j}", ids, 4, eligible, weight))
        ends = [name for name in names if name in valid]
        if args.arm in ("first", "last", "crossed"):
            assert all(
                abs(sum(w for key, w in identities if key == m) - [ends[0], ends[-1]].count(m)) < 1e-6
                for m in names
            )
        if args.arm == "verify":
            pair = []
            for j, m in enumerate(names):
                ids = encode(tok, args.reader, verify_msg(prompt, p.proposals[m][i]), prefix="")
                assert len(ids) <= 3584
                target = int(m in valid)
                pair.append(Example(f"{uid}-{j}", ids, 2, (target,), (1.0 - target, float(target))))
        stats[f"valid_{len(ends)}"] += 1
        result.append(pair)
        audit.append((uid, names, sorted(valid), sorted([ends[0], ends[-1]]), [hx(x) for x in tokens]))
        if len(result) >= SIZE[task]:
            break
    n = len(result) // 4 * 4
    assert n >= 200
    record = dict(
        questions_kept=n,
        rows=[u[0] for u in audit[:n]],
        endpoint=hx(audit[:n]),
        sources=p.hashes,
        counts=dict(stats),
        discarded=len(result) - n,
    )
    record["rows"] = hx(record["rows"])
    return [x for group in result[:n] for x in group], record


def inputs(task, p, tok, reader, order, verify=False, stems=None):
    from .choice import Example, encode
    from .paired import stem, render

    schema = load_json(ORAL / "e23_c2/sql_schemas.json") if task == "bird" else None
    if stems is not None:
        assert len(stems) == len(p.rows)
    rows = []
    for i, (r, view) in enumerate(zip(p.rows, order, strict=True)):
        uid = str(r["id"])
        prompt = stem(task, r, schema) if stems is None else stems[i]
        if verify:
            text = verify_msg(prompt, p.proposals[view][i])
            valid = (int(p.ok[view][i]),)
            k = 2
        else:
            text = render(prompt, [p.proposals[m][i] for m in view], 0)
            valid = tuple(j for j, m in enumerate(view) if p.ok[m][i])
            k = len(view)
        ids = encode(tok, reader, text, prefix="")
        assert len(ids) < 16384
        rows.append(Example(uid, ids, k, valid))
    return rows


def evaluate(model, tok, args, root, source, panel=None, stems=None):
    from .choice import infer

    task = args.task
    p = load_panel(task, models=FIXED + TEST[task]) if panel is None else panel
    verify = args.arm.startswith("verify")
    views = {}
    if verify:
        for m in (*FIXED, *TEST[task]):
            views[m] = [m] * len(p.rows)
    else:
        for m in TEST[task]:
            for s in range(4):
                views[f"{m}_{s}"] = [order_for(task, r["id"], m, s) for r in p.rows]
    files = {}
    for k, order in views.items():
        file = root / (k + ".json")
        rows = inputs(task, p, tok, args.reader, order, verify, stems)
        config = dict(
            ids=hx([r.uid for r in rows]),
            tokens=sum(len(r.prompt) for r in rows),
            order=hx(order),
            longest=max(len(r.prompt) for r in rows),
            prompt_digest=hx([hx(r.prompt) for r in rows]),
            trained=source,
        )
        if file.exists():
            assert load_json(file)["meta"] == config
        else:
            print("test", k, config["tokens"])
            t = time.monotonic()
            scores = infer(model, tok, rows, bs=24, tokens=21504)
            save_json(file, dict(scores=scores, meta=config, seconds=time.monotonic() - t))
        files[k] = sha256_file(file)
    save_json(
        root / "complete.json",
        dict(args=vars(args), fit=source, scores=files, proposals=p.hashes, head=git_head_sha()),
    )
    print("complete", root)


def main(args):
    import torch
    from .choice import load_reader, train

    root = path(args.tag, args.task, args.reader, args.arm, args.seed)
    if (root / "complete.json").exists():
        raise RuntimeError("Already complete")
    print(args)
    receipt = root / "training.json"
    if receipt.exists():
        info = load_json(receipt)
        assert info["args"] == vars(args)
        if info["stats"]:
            assert info["stats"]["adapter"] == sha256_file(root / "adapter/adapter_model.safetensors")
        model, tok = load_reader(args.reader, root / "adapter" if info["stats"] else None)
    else:
        model, tok = load_reader(args.reader)
        bill = {}
        stats = {}
        if args.arm not in ("base", "verify_base"):
            rows, bill = train_data(args.task, tok, args)
            print("enrolled", bill["questions_kept"], bill["counts"], len(rows))
            model, stats = train(model, tok, rows, args.seed, adapter=root / "adapter")
        save_json(
            receipt,
            dict(
                args=vars(args),
                stats=stats,
                fit=bill,
                head=git_head_sha(),
                device=torch.cuda.get_device_name(),
            ),
        )
    evaluate(model, tok, args, root, sha256_file(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TEST)
    p.add_argument("reader")
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--seed", default=140601, type=int)
    p.add_argument("--tag", default="screen")
    main(p.parse_args())
