"""One frozen writer for both source pairs, all problems and all display orders."""

from argparse import ArgumentParser
from time import monotonic
import sys
import os
import gzip
import json
from tiebench import sha256_file, load_json, save_json, git_head_sha
from . import (
    path_pack as cache,
    path_values as p,
    mode_engine,
    math_generate,
    invoice_run,
)
from .crossover import infer

WEIGHTED = True


def station(reader, arm, seed):
    assert reader in p.READERS and arm in p.ARMS and seed in p.SEEDS
    assert arm != "base" or seed == p.SEEDS[0]
    cfg = dict(
        reader=reader,
        arm=arm,
        seed=seed,
        cap=96,
        probe=False,
        batch=96,
        budget=20000,
        limit=2048,
        program=sha256_file(__file__),
        protocol=p.LOCK,
        cache={k: sha256_file(cache.paths(reader, k)[1]) for k in ("train", "test")},
    )
    return p.HIDDEN / "fits" / f"{reader}_{arm}_{seed}", cfg


def training(cfg, tok):
    rows, meta = cache.read(cfg["reader"], "train")
    batch, proof = p.build(rows, cfg["seed"], cfg["arm"])
    assert proof == meta["seeds"][str(cfg["seed"])]
    return batch, proof


def unpack(rows):
    queries = []
    measure = []
    codes = {}
    for name, x, paths in rows:
        queries.append((name, x))
        if paths:
            codes[name] = [int(bool(a)) for a in paths]
            kept = [a for a in paths if a]
            if kept:
                measure.append((name, x, kept))
    return queries, measure, codes


def measure_logp(model, pad, requests, codes):
    logs = {}
    for i in range(0, len(requests), 6):
        batch = requests[i : i + 6]
        logs.update(invoice_run.mass(model, pad, batch))
    ans = {}
    for name, keep in codes.items():
        vals = iter(logs.get(name, []))
        ans[name] = [next(vals) if ok else None for ok in keep]
        assert not list(vals)
    return ans


def run(reader, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(reader, arm, seed)
    dest = folder / "complete.json"
    if dest.exists():
        assert load_json(dest)["config"] == cfg
        return
    wall = monotonic()
    data, stats = cache.read(reader, "test")
    queries, measure, codes = unpack(data)
    assert len(queries) == stats["n"]
    print("enrollment", stats, flush=True)
    model, tok = math_generate.load_model(reader)
    trained = None
    if arm != "base":
        model, trained = mode_engine.fit(model, tok, cfg, sys.modules[__name__])
    model.eval()
    tok.padding_side = "left"
    job = os.environ["SLURM_JOB_ID"]
    t1 = monotonic()
    with torch.inference_mode():
        rows = infer(model, tok, [i for i, x in queries], [x for i, x in queries], cfg)
        t2 = monotonic()
        logs = measure_logp(
            model if arm == "base" else model.base_model.model,
            tok.pad_token_id,
            measure,
            codes,
        )
    folder.mkdir(exist_ok=True, parents=True)
    local = folder / (job + ".json.gz")
    assert not local.exists()
    with gzip.open(local, "wt", compresslevel=2) as f:
        json.dump(dict(rows=rows, logp=logs), f, allow_nan=False, separators=(",", ":"))
    seconds = monotonic() - wall
    rec = dict(
        config=cfg,
        train=trained,
        job=job,
        head=git_head_sha(),
        gpu=torch.cuda.get_device_name(),
        file=sha256_file(local),
        seconds=seconds,
        decode=t2 - t1,
        paths=monotonic() - t2,
    )
    save_json(dest, rec)
    print("recorded", folder.name, round(seconds, 3))


def arguments(check=False):
    a = ArgumentParser()
    a.add_argument("reader", choices=p.READERS)
    a.add_argument("arm", choices=p.ARMS)
    a.add_argument("seed", type=int, choices=p.SEEDS)
    if check:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**arguments())
