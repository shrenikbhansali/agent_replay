"""Disjoint prompts and unguided proposal generation for signed-advice transfer."""

import argparse
from collections import Counter
from fractions import Fraction
import json
import os
import re
import time

from tiebench import git_head_sha, hx, load_json, save_json, sha256_file
from . import (
    NEW,
    ROOT,
    RUN,
    once,
    equation_bank as b,
    math_data as math,
    math_generate,
    crossover,
    inherit_inputs,
)

PLAN = ROOT / "prereg/v4_signed_bank.md"
HOME = RUN / "signed_bank"
SRC = {
    "asdiv": (once.HOME / once.SRC["asdiv"][0], once.SRC["asdiv"][1]),
    "multi": (
        once.HOME / "arithmetic/multiarith.jsonl",
        "12e8295088364af21fb6591dbdbd1dda452aade57227f63d725677471ded2951",
    ),
    "table": (
        NEW / "tabmwp/train.json",
        "63e57d9a212740f080d4e08657d7aeda3d9f95b26c74a1bdfd9c576846d9b828",
    ),
    "math": (math.SOURCE, math.DIGEST),
}
MODELS = ("gr8", "ms24")


def candidates(name):
    src, digest = SRC[name]
    assert sha256_file(src) == digest
    if name == "asdiv":
        for i, (q, gold, _) in enumerate(once.raw(name)):
            if gold:
                yield str(i), q, Fraction(gold)
    elif name == "multi":
        for i, line in enumerate(src.read_bytes().splitlines()):
            r = json.loads(line)
            yield str(i), r["input"].strip(), b.exact(r["target"])
    elif name == "table":
        for k, r in load_json(src).items():
            if r["ans_type"] not in ("integer_number", "decimal_number"):
                continue
            assert not r["choices"] and r["split"] == "train"
            q = "\n".join(
                t.strip()
                for t in (r["table_title"], r["table"], r["question"])
                if t and t.strip()
            )
            yield str(k), q, b.exact(r["answer"])
    else:
        import pyarrow.parquet as pq

        for i, r in enumerate(pq.read_table(src).to_pylist()):
            q = r["problem"].strip()
            value = math.numeric(math.boxed(r["solution"]))
            if value is not None and len(q) <= 1200:
                yield str(i), q, Fraction(value)


def template(q):
    return re.sub("[0-9]+", "#", inherit_inputs.clean(q))


def cohort():
    used = {template(q) for k in b.SOURCES for _, q, _ in b.cases(k)}
    records = {}
    stats = {}
    for k in SRC:
        data = sorted(candidates(k), key=lambda x: hx(["advice-bank", k, x[0]]))
        rows = []
        counts = Counter(eligible=len(data))
        for uid, q, gold in data:
            sig = template(q)
            if sig in used:
                counts["filtered"] += 1
                continue
            used.add(sig)
            if len(rows) >= 4096:
                counts["capped"] += 1
                continue
            rows.append((k + "-" + uid, q, gold))
        assert len({r[0] for r in rows}) == len(rows) > 0
        stats[k] = dict(
            **counts,
            n=len(rows),
            ordered=hx([(u, q, str(y)) for u, q, y in rows]),
            source=SRC[k][1],
        )
        records[k] = rows
    return records, stats


def inputs(model, part, tok):
    bank, stats = cohort()
    data = [(u, q) for k in SRC for u, q, y in bank[k]][part::4]
    enc = [
        v
        for i in range(0, len(data), 96)
        for v in b.render(tok, model, data[i : i + 96])
    ]
    ids = [u for u, q in data]
    assert len(enc) == len(ids) and max(map(len, enc)) < 8192
    return (
        ids,
        enc,
        dict(
            part=part,
            model=model,
            bank=stats,
            ordered=hx(ids),
            n=len(enc),
            token_ids=hx(enc),
            pin=sha256_file(ROOT / "env" / (model + ".json")),
            template=hx(tok.chat_template),
            protocol=sha256_file(PLAN),
            program=sha256_file(__file__),
            modules={
                m.__name__: sha256_file(m.__file__)
                for m in (once, b, math, math_generate, crossover, inherit_inputs)
            },
            limit=8192,
            cap=96,
            batch=64 if model == "gr8" else 36,
            budget=14500,
            probe=False,
        ),
    )


def run(model, part):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = time.monotonic()
    folder = HOME / f"{model}-{part}"
    end = folder / "complete.json"
    assert not end.exists()
    job = os.environ["SLURM_JOB_ID"]
    net, tok = math_generate.load_model(model)
    ids, enc, cfg = inputs(model, part, b.prep(tok, model))
    print("generate", model, part, len(ids))
    rows = crossover.infer(net, tok, ids, enc, cfg)
    sig = save_json(folder / (job + ".json"), rows, privacy_check=False)
    save_json(
        end,
        dict(
            config=cfg,
            job=job,
            commit=git_head_sha(),
            gpu=torch.cuda.get_device_name(),
            file=sig,
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("model", choices=MODELS)
    cli.add_argument("part", type=int, choices=range(4))
    run(**vars(cli.parse_args()))
