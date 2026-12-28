"""One fit per proposal-free intervention. All new tests use a single frozen writer."""

from argparse import ArgumentParser
from time import monotonic
import gzip
import json
import os
import sys

from tiebench import save_json, sha256_file, git_head_sha, load_json
from . import group_data as d, group_bank as b, mode_engine, math_generate, crossover

WEIGHTED = True


def station(reader, dose, arm, seed):
    assert reader in d.WRITERS and dose in d.DOSES and seed in d.SEEDS and arm in d.ARMS
    assert arm != "base" or (dose == 0 and seed == d.SEEDS[0])
    manifest = b.paths(reader)[2]
    assert load_json(manifest)["source"] == b.source(reader)
    key = f"{reader}_{dose}_{arm}_{seed}"
    return d.LOCAL / "fits" / key, dict(
        reader=reader,
        arm=arm,
        dose=dose,
        seed=seed,
        data=sha256_file(manifest),
        plan=d.LOCK,
        program=sha256_file(__file__),
        engine=sha256_file(mode_engine.__file__),
        decode=sha256_file(crossover.__file__),
        load=sha256_file(math_generate.__file__),
        batch=96,
        budget=20000,
        cap=96,
        limit=1024,
        probe=False,
    )


def training(cfg, tok):
    raw, _, meta = b.load(cfg["reader"])
    rows, proof = b.batch(raw, cfg["dose"], cfg["seed"], cfg["arm"])
    assert proof == meta["schedules"][str(cfg["dose"]) + "_" + str(cfg["seed"])]
    return rows, proof


def run(reader, dose, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(reader, dose, arm, seed)
    target = folder / "complete.json"
    if target.exists():
        assert load_json(target)["config"] == cfg
        return
    start = monotonic()
    model, tok = math_generate.load_model(reader)
    trained = None
    if arm != "base":
        model, trained = mode_engine.fit(model, tok, cfg, sys.modules[__name__])
    _, queries, meta = b.load(reader)
    assert len(queries) == meta["tests"]["n"]
    keys, tokens = map(list, zip(*queries))
    model.eval()
    tok.padding_side = "left"
    before = monotonic()
    with torch.inference_mode():
        results = crossover.infer(model, tok, keys, tokens, cfg)
    job = os.environ["SLURM_JOB_ID"]
    folder.mkdir(exist_ok=True, parents=True)
    source = folder / (job + ".json.gz")
    assert not source.exists() and len(results) == len(queries)
    with gzip.open(source, "wt", compresslevel=3) as f:
        json.dump(results, f, allow_nan=False, separators=(",", ":"))
    proof = dict(
        job=job,
        head=git_head_sha(),
        train=trained,
        config=cfg,
        output_hash=sha256_file(source),
        elapsed=monotonic() - start,
        inference=monotonic() - before,
        n=len(queries),
        device=torch.cuda.get_device_name(),
    )
    save_json(target, proof)
    print("completed", folder.name, proof["elapsed"])


def args(verify=False):
    cli = ArgumentParser()
    cli.add_argument("reader", choices=d.WRITERS)
    cli.add_argument("dose", type=int, choices=d.DOSES)
    cli.add_argument("arm", choices=d.ARMS)
    cli.add_argument("seed", type=int, choices=d.SEEDS)
    if verify:
        cli.add_argument("--check", action="store_true")
    return vars(cli.parse_args())


if __name__ == "__main__":
    run(**args())
