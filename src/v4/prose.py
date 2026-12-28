"""Ordinary free reasoning with and without proposals plus a matched writer transfer test."""

from argparse import ArgumentParser
from time import monotonic
from pathlib import Path
import os
import gzip
import json

from tiebench import hx, load_json, save_json, sha256_file, model_path, git_head_sha
from . import ROOT, REPORT, RUN, path_values as p, path_run as prev, path_pack as cache
from . import crossover, math_generate, math_data, mode_engine, name_design

PLAN = "757b3234dce1597a23e549b72f897ae0ccdbcb685fe7a522306ba45e294909a7"
OUT = REPORT / "prose"
LOCAL = RUN / "prose"
MODELS = p.READERS
STOCK = ("gsm", "svamp") + tuple("tab" + str(i) for i in range(6))
TEACH = ("forkF", "forkL")
NAMES = STOCK + TEACH
MODES = ("solo", "left", "right")
BANK = OUT / "bank.json"
BASE = (
    math_generate.QUESTION
    + " For a percentage question give the result in percentage points."
)
HELP = " You may use either of the two proposed calculations below, or ignore them and solve independently. One or both can be wrong."


def snapshot(reader):
    assert sha256_file(ROOT / "prereg/v4_free_response.md") == PLAN
    folder = model_path(reader)
    config = {
        k: sha256_file(folder / k)
        for k in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        )
        if (folder / k).is_file()
    }
    return dict(
        reader=reader,
        plan=PLAN,
        checkpoint=config,
        impl=sha256_file(__file__),
        code={
            Path(m.__file__).stem: sha256_file(m.__file__)
            for m in (
                p,
                p.g,
                p.g.expr,
                p.g.b,
                prev,
                cache,
                crossover,
                math_generate,
                math_data,
                mode_engine,
                name_design,
            )
        },
        previous={q: sha256_file(cache.paths(reader, q)[1]) for q in ("train", "test")},
    )


def text(q, s, t, mode):
    if mode == "solo":
        return BASE + "\n\n" + q
    assert mode in ("left", "right")
    a, b = (s, t) if mode == "left" else (t, s)
    return (
        BASE
        + HELP
        + "\n\n"
        + q
        + "\n\nProposed calculation\n"
        + a
        + "\n\nProposed calculation\n"
        + b
    )


def split():
    n = 0
    for task, i, q, gold, a, b in p.g.roster("o37", "test"):
        tag = task
        if task == "tab":
            tag += str(n % 6)
            n += 1
        yield tag, (task, i, q, gold, a, b)
    assert n == 5710


def queries(tok, reader):
    batches = {u: [] for u in STOCK + ("trained",)}
    for part, (task, i, q, gold, (s, x), (t, y)) in split():
        keep = p.conflict(q, gold, x, y)
        for mode in MODES:
            ids = p.v.encode(tok, reader, text(q, s, t, mode))
            key = i + ":" + mode
            batches[part].append([key, ids])
            if keep and mode != "solo":
                batches["trained"].append([key, ids])
    keys = [z[0] for tag in STOCK for z in batches[tag]]
    assert len(keys) == len(set(keys)) == 8029 * 3
    assert len(batches["trained"]) == 924 * 2
    assert {z[0] for z in batches["trained"]} <= set(keys)
    return batches


def cachepath(reader, tag):
    return LOCAL / "inputs" / f"{reader}_{tag}.gz"


def enroll(check):
    docs = {}
    for reader, tok in p.tokenizers(MODELS).items():
        meta = snapshot(reader)
        panels = {}
        for tag, rows in queries(tok, reader).items():
            f = cachepath(reader, tag)
            if not f.exists() and not check:
                cache.write(f, rows)
            assert all(x == y for x, y in zip(rows, cache.decode(f), strict=True))
            widths = [len(x) for k, x in rows]
            assert max(widths) < 2048
            panels[tag] = dict(
                file=sha256_file(f),
                keys=hx([k for k, x in rows]),
                inputs=hx(rows),
                longest=max(widths),
                tokens=sum(widths),
                n=len(rows),
            )
        docs[reader] = dict(meta=meta, parts=panels)
        print(reader, {k: t["n"] for k, t in panels.items()}, flush=True)
    if not check and not BANK.exists():
        save_json(BANK, docs)
    assert load_json(BANK) == docs
    print("checked", hx(docs))


def station(reader, part, seed):
    assert reader in MODELS and part in NAMES
    fit = part in TEACH
    assert seed in p.SEEDS if fit else seed == 0
    meta = load_json(BANK)[reader]
    assert meta["meta"] == snapshot(reader)
    key = "trained" if fit else part
    inp = meta["parts"][key]
    assert sha256_file(cachepath(reader, key)) == inp["file"]
    cfg = dict(
        reader=reader,
        group=part,
        seed=seed,
        manifest=sha256_file(BANK),
        protocol=PLAN,
        batch=64,
        budget=17000,
        limit=2048,
        cap=512,
        probe=False,
        pack=key,
    )
    if fit:
        cfg["previous"] = prev.station(reader, part, seed)[1]
    return LOCAL / "fits" / f"{reader}_{part}_{seed}", cfg


def retrieve(cfg):
    f = cachepath(cfg["reader"], cfg["pack"])
    batch = list(cache.decode(f))
    pin = load_json(BANK)[cfg["reader"]]["parts"][cfg["pack"]]
    assert len(batch) == pin["n"] and hx(batch) == pin["inputs"]
    return batch


def run(reader, part, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    t = monotonic()
    folder, cfg = station(reader, part, seed)
    done = folder / "complete.json"
    if done.exists():
        assert load_json(done)["config"] == cfg
        return
    data = retrieve(cfg)
    model, tok = math_generate.load_model(reader)
    stats = None
    if part in TEACH:
        model, stats = mode_engine.fit(model, tok, cfg["previous"], prev)
        assert (
            stats["contract"]
            == load_json(cache.paths(reader, "train")[1])["summary"]["seeds"][str(seed)]
        )
    tok.padding_side = "left"
    model.eval()
    job = os.environ["SLURM_JOB_ID"]
    t1 = monotonic()
    with torch.inference_mode():
        rows = crossover.infer(
            model, tok, [z[0] for z in data], [z[1] for z in data], cfg
        )
    seconds = monotonic() - t1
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
        training=stats,
        decoding=seconds,
        total=monotonic() - t,
        file=sha256_file(raw),
        tokens=sum(z["n_out"] for z in rows),
    )
    save_json(done, receipt)
    print(
        "verified",
        folder.name,
        len(rows),
        receipt["tokens"],
        round(receipt["total"], 2),
    )


def args(check=False):
    a = ArgumentParser()
    a.add_argument("reader", choices=MODELS + (() if check else ("enroll", "verify")))
    a.add_argument("part", nargs="?", choices=NAMES)
    a.add_argument("seed", nargs="?", type=int, default=0)
    if check:
        a.add_argument("--check", action="store_true")
    return a.parse_args()


if __name__ == "__main__":
    z = args()
    if z.reader in ("enroll", "verify"):
        enroll(z.reader == "verify")
    else:
        run(**vars(z))
