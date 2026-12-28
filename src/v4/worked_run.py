"""Generate whole numerical responses to an unfixed query after a worked example."""

from argparse import ArgumentParser
from time import monotonic
import sys
import os
import gzip
import json
from tiebench import sha256_file, load_json, save_json, git_head_sha, hx
from . import (
    worked as w,
    worked_bank,
    mode_engine,
    math_generate,
    path_run,
    crossover,
    name_design,
)

WEIGHTED = True


def station(reader, arm, seed):
    assert reader in w.READERS and arm in w.ARMS and seed in w.SEEDS
    bank = load_json(w.BANK)
    assert bank["protocol"] == w.PLAN and bank["program"] == sha256_file(w.__file__)
    assert bank["bank"] == sha256_file(worked_bank.__file__)
    for mod in (
        mode_engine,
        math_generate,
        name_design,
        crossover,
        w.v,
        w.p,
        w.pack,
        w.p.g,
        w.p.g.expr,
        w.p.g.b,
        w.pack.gen,
    ):
        assert bank["helpers"][mod.__name__.split(".")[-1]] == sha256_file(mod.__file__)
    assert all(
        sha256_file(w.pack.paths(reader, t)[1]) == v
        for t, v in bank["assets"][reader].items()
    )
    return w.PRIVATE / "fits" / f"{reader}_{arm}_{seed}", dict(
        reader=reader,
        arm=arm,
        seed=seed,
        cap=96,
        probe=False,
        batch=96,
        budget=20000,
        limit=w.LIMIT,
        program=sha256_file(__file__),
        decoder=sha256_file(path_run.__file__),
        protocol=w.PLAN,
        bank=sha256_file(w.BANK),
    )


def training(cfg, tok):
    data, meta = w.read(cfg["reader"], "train")
    rows, proof = w.training(data, cfg["seed"], cfg["arm"])
    assert proof == meta["data"][cfg["reader"]]["train"][str(cfg["seed"])]
    return rows, proof


def run(reader, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(reader, arm, seed)
    receipt = folder / "complete.json"
    if receipt.exists():
        assert load_json(receipt)["config"] == cfg
        return
    start = monotonic()
    queries, meta = w.read(reader, "test")
    assert meta["data"][reader]["test"] == hx(queries)
    raw, measure, codes = path_run.unpack(queries)
    model, tok = math_generate.load_model(reader)
    model, stats = mode_engine.fit(model, tok, cfg, sys.modules[__name__])
    model.eval()
    tok.padding_side = "left"
    with torch.inference_mode():
        t1 = monotonic()
        rows = crossover.infer(
            model, tok, [k for k, _ in raw], [ids for k, ids in raw], cfg
        )
        t2 = monotonic()
        logs = path_run.measure_logp(
            model.base_model.model,
            tok.pad_token_id,
            sorted(measure, key=lambda x: -len(x[1])),
            codes,
        )
    assert len(rows) == len(raw) == len(logs)
    folder.mkdir(parents=True, exist_ok=True)
    job = os.environ["SLURM_JOB_ID"]
    out = folder / (job + ".json.gz")
    assert not out.exists()
    with gzip.open(out, "wt", compresslevel=2) as f:
        json.dump(dict(rows=rows, log=logs), f, allow_nan=False, separators=(",", ":"))
    save_json(
        receipt,
        dict(
            config=cfg,
            job=job,
            head=git_head_sha(),
            gpu=torch.cuda.get_device_name(),
            train=stats,
            n=len(rows),
            decode=t2 - t1,
            paths=monotonic() - t2,
            total=monotonic() - start,
            file=sha256_file(out),
        ),
    )
    print("verified", folder.name, len(raw), round(monotonic() - start, 2))


def args(check=False):
    a = ArgumentParser()
    a.add_argument("reader", choices=w.READERS)
    a.add_argument("arm", choices=w.ARMS)
    a.add_argument("seed", type=int, choices=w.SEEDS)
    if check:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**args())
