"""Collect target explanations without showing any other proposal, key or order."""

from argparse import ArgumentParser
import gzip
import json
import os
from pathlib import Path
from time import monotonic
from tiebench import git_head_sha, model_path, hx, sha256_file, load_json, save_json
from . import (
    ROOT,
    REPORT,
    RUN,
    trace_data,
    prose,
    crossover,
    math_generate,
    path_values as p,
)

PLAN = "6d8d20874d59e04b77c2c188276333aed5859c549238b2f15c7e27997f3a7d40"
TEACHER = "o332"
OUT = REPORT / "explanations"
LOCAL = RUN / "explanations"
PARTS = tuple(range(8))
INSTR = (
    " Use the calculation below as your solution plan. Explain the reasoning in your own words, "
    "showing how the intermediate results lead to the answer. Be concise. Give just your solution, "
    "without referring to this instruction or to a supplied plan."
)


def roster():
    ties, single = [], []
    for r in trace_data.original():
        i, q, g, s, t, x, y = r
        ok = [v.final == g for v in (x, y)]
        assert any(ok)
        if all(ok):
            if p.trace(x) != p.trace(y):
                ties.append(r)
        else:
            single.append(r)
    assert len(ties) == 1139 and len(single) == 1773
    return ties + sorted(single, key=lambda z: hx(["explain-winner", z[0]]))[:800]


def questions():
    items = []
    for i, q, g, s, t, x, y in roster():
        for j, (a, z) in enumerate(((s, x), (t, y))):
            if z.final == g:
                key = f"{i}:{j}"
                items.append(
                    (key, prose.BASE + INSTR + "\n\n" + q + "\n\nCalculation\n" + a)
                )
    assert len(items) == len({k for k, v in items}) == 3078
    return sorted(items, key=lambda pair: hx(["explain-shard", pair[0]]))


def meta(tag, model):
    assert sha256_file(ROOT / "prereg/v4_explanations.md") == PLAN
    folder = model_path(model)
    return dict(
        plan=PLAN,
        condition=tag,
        model=model,
        library={
            Path(m.__file__).stem: sha256_file(m.__file__)
            for m in (
                trace_data,
                p,
                p.g,
                p.g.expr,
                p.g.b,
                p.v,
                prose,
                prose.name_design,
                crossover,
                math_generate,
            )
        },
        program=sha256_file(__file__),
        checkpoint={
            k: sha256_file(folder / k)
            for k in (
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            )
            if (folder / k).is_file()
        },
    )


def station(shard, items):
    assert shard in PARTS
    return LOCAL / "teacher" / str(shard), dict(
        **meta("teacher", TEACHER),
        shard=shard,
        batch=14,
        limit=2048,
        cap=384,
        probe=False,
        budget=7500,
        inputs=hx(items),
    )


def deliver(start, folder, cfg, model, tok, data, proof):
    import torch

    job = os.environ["SLURM_JOB_ID"]
    tok.padding_side = "left"
    model.eval()
    t = monotonic()
    with torch.inference_mode():
        rows = crossover.infer(
            model, tok, [z[0] for z in data], [z[1] for z in data], cfg
        )
    seconds = monotonic() - t
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / (job + ".json.gz")
    assert not raw.exists() and len(rows) == len(data)
    with gzip.open(raw, "wt", compresslevel=2) as f:
        json.dump(rows, f, separators=(",", ":"), allow_nan=False)
    receipt = dict(
        job=job,
        head=git_head_sha(),
        gpu=torch.cuda.get_device_name(),
        config=cfg,
        n=len(rows),
        training=proof,
        decoding=seconds,
        total=monotonic() - start,
        file=sha256_file(raw),
        tokens=sum(z["n_out"] for z in rows),
    )
    save_json(folder / "complete.json", receipt)
    print(
        "verified",
        folder.name,
        len(rows),
        receipt["tokens"],
        round(receipt["total"], 2),
    )


def collect(folder, cfg):
    done = folder / "complete.json"
    r = load_json(done)
    assert r["config"] == cfg
    f = folder / (r["job"] + ".json.gz")
    assert sha256_file(f) == r["file"]
    with gzip.open(f, "rt") as g:
        rows = json.load(g)
    assert len(rows) == r["n"] and sum(z["n_out"] for z in rows) == r["tokens"]
    assert all(
        1 <= z["n_out"] <= cfg["cap"] and (z["ended"] or z["n_out"] == cfg["cap"])
        for z in rows
    )
    return r, rows


def run(shard):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    items = questions()[shard :: len(PARTS)]
    folder, cfg = station(shard, items)
    if (folder / "complete.json").exists():
        collect(folder, cfg)
        return
    model, tok = math_generate.load_model(TEACHER)
    data = [(k, p.v.encode(tok, TEACHER, q)) for k, q in items]
    deliver(start, folder, cfg, model, tok, data, None)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("shard", choices=PARTS, type=int)
    run(a.parse_args().shard)
