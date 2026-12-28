"""Optional offline reconstruction of the one-operation study from public inputs."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import math
import os

import numpy as np
import fit_core as engine
import materials as data
import one_step as one
import treatment as mixed
import paired_training as paired


def save_new(dest, payload):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("x") as f:
        json.dump(payload, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def model(key):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.backends.cuda.enable_cudnn_sdp(False)
    path = data.model_path(key)
    tok = data.prep(AutoTokenizer.from_pretrained(path, local_files_only=True), key)
    net = AutoModelForCausalLM.from_pretrained(
        path,
        device_map={"": 0},
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_safetensors=True,
    ).eval()
    return net, tok


def proposals(reader):
    import torch

    dest = data.PROPOSALS / (reader + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    rows = data.materials("train")
    net, tok = model(reader)
    inputs = [
        x
        for i in range(0, len(rows), 128)
        for x in data.render(tok, reader, rows[i : i + 128])
    ]
    cfg = dict(probe=False, limit=8192, cap=96, batch=96, budget=22000)
    assert len(inputs) == len(rows) and max(map(len, inputs)) < cfg["limit"]
    with torch.inference_mode():
        result = engine.infer(net, tok, [k for k, q in rows], inputs, cfg)
    save_new(dest, result)
    print("Recorded", len(result), "arithmetic suggestions.")


def questions():
    items, counts = one.materials()
    total = {k: v["cuts"]["keep"] for k, v in counts.items()}
    assert total == dict(asdiv=568, singleop=417, svamp=270)
    print("Questions", total, engine.hx(items))
    return items


def prepare(reader, regime, arm, seed, items):
    toks = mixed.tokenizers(mixed.READERS)
    tok = toks[reader]
    inputs, meta = one.encoded(tok, reader, items)
    if regime == "paired":
        batches, summary = paired.paired(reader)
        rows, contract = paired.build(batches, seed, arm)
    else:
        grid, summary = mixed.census(toks)
        batches, changes = mixed.encode_grid(reader, tok, grid)
        rows, contract = mixed.build(batches, seed, arm)
        summary.update(changes)
    assert len(rows) == contract["steps"] * 16
    active = Counter()
    for start in range(0, len(rows), 16):
        block = rows[start : start + 16]
        for (q, a, u), (p, b, v) in zip(block[::2], block[1::2], strict=True):
            assert a == b and len(a) == len(u) == len(v)
            assert all(i + j == 2 for i, j in zip(u, v))
            edited = sum(i != 1 for i in u)
            assert edited in [0, 1]
            active[str(edited)] += 1
    print("Training census", summary)
    print("Changes per target pair", dict(active))
    return rows, contract, inputs, meta


def score(items, queries, rows, lp):
    lookup = {q["id"]: q for q in rows}
    assert len(lookup) == len(rows) == len(queries) == len(lp)
    by_id = {q["id"]: q for q in items}
    scores = {}
    for key, ids, paths in queries:
        uid, kind, pos = key.rsplit("_", 2)
        item = by_id[uid]
        row = lookup[key]
        assert row["n_in"] == len(ids)
        record = one.point(row, item, paths, lp[key])
        delta = sum(lp[key][0]) - sum(lp[key][1])
        relative = math.exp(-float(np.logaddexp(0.0, -delta)))
        scores[key] = [float(z) for z in record] + [float(relative), float(delta)]
    assert len(scores) == len(lookup)
    return scores


def main(args):
    os.umask(0o077)
    if args.stage == "questions":
        questions()
        return
    if args.stage == "proposals":
        proposals(args.reader)
        return
    modes = paired if args.regime == "paired" else mixed
    assert args.arm in modes.ARMS and args.arm != "base"
    seed = modes.SEEDS[args.fit - 1]
    dest = Path("outputs") / f"{args.regime}_{args.reader}_{args.arm}_{seed}.json"
    if dest.exists():
        raise FileExistsError(dest)
    items = questions()
    rows, contract, queries, meta = prepare(
        args.reader, args.regime, args.arm, seed, items
    )
    print("Contract", contract)
    print("Test inputs", meta)
    if args.stage == "design":
        print("No training requested.")
        return
    import torch

    net, tok = model(args.reader)

    def ready(cfg, tokenizer):
        return rows, contract

    design = SimpleNamespace(WEIGHTED=True, training=ready)
    net, stats = engine.fit(net, tok, dict(seed=seed), design)
    net.eval()
    tok.padding_side = "left"
    cfg = dict(batch=96, limit=2048, cap=96, probe=False, budget=20000)
    with torch.inference_mode():
        predictions = engine.infer(
            net, tok, [q[0] for q in queries], [q[1] for q in queries], cfg
        )
        ordered = sorted(queries, key=lambda q: -len(q[1]))
        lp = engine.token_paths(net.base_model.model, tok.pad_token_id, ordered)
    grades = score(items, queries, predictions, lp)
    save_new(
        dest,
        dict(
            protocol=vars(args),
            prompts=meta,
            training=stats,
            labels=one.OUTCOMES + ("relative", "log_odds"),
            grades=grades,
        ),
    )
    print("Wrote local grades to", dest)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("questions", "proposals", "design", "fit"))
    cli.add_argument("--regime", choices=("mixed", "paired"), default="mixed")
    cli.add_argument("--reader", choices=mixed.READERS, default="o37")
    cli.add_argument("--arm", choices=mixed.ARMS[:-1], default="forkF")
    cli.add_argument("--fit", type=int, choices=(1, 2, 3), default=1)
    main(cli.parse_args())
