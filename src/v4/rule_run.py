"""Replay the arithmetic fit and vary instruction binding without changing token counts."""

from argparse import ArgumentParser
from time import monotonic
import gzip
import json
import os
from tiebench import sha256_file, save_json, git_head_sha, load_json, hx
from . import apply_rule as d, once_run as base, mode_engine, math_generate, crossover


def station(m, arm, seed):
    assert arm in d.ARMS
    _, parent = base.station(m, arm, seed)
    proof = d.files(m)[0]
    assert d.meta(m) == load_json(proof)["meta"]
    cfg = dict(
        m=m,
        arm=arm,
        seed=seed,
        original=parent["original"],
        recipe=sha256_file(proof),
        source=sha256_file(__file__),
        protocol=d.LOCK,
    )
    return d.WORK / "fits" / f"{m}_{arm}_{seed}", cfg


def run(m, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(m, arm, seed)
    done = folder / "complete.json"
    if done.exists():
        assert load_json(done)["config"] == cfg
        return
    t = monotonic()
    queries, bank = d.retrieve(m)
    assert hx(queries) == bank["queries"]
    model, tok = math_generate.load_model(m)
    model, proof = mode_engine.fit(model, tok, cfg["original"], base.old)
    assert (
        proof["contract"]
        == load_json(d.cache.paths(m, "train")[1])["summary"]["seeds"][str(seed)]
    )
    model.eval()
    tok.padding_side = "left"
    with torch.inference_mode():
        t1 = monotonic()
        keys = [k for k, _, _ in queries]
        rows = crossover.infer(
            model, tok, keys, [w for _, w, _ in queries], cfg["original"]
        )
        t2 = monotonic()
        ranked = sorted((row for row in queries if row[2]), key=lambda z: -len(z[1]))
        net = model.base_model.model
        lp = base.token_paths(net, tok.pad_token_id, ranked)
        alt = d.d.v.mass(net, tok.pad_token_id, ranked[:24])
        assert (
            max(abs(sum(lp[k][i]) - a) for k, z in alt.items() for i, a in enumerate(z))
            < 1e-5
        )
    folder.mkdir(parents=True, exist_ok=True)
    job = os.environ["SLURM_JOB_ID"]
    ref = folder / (job + ".json.gz")
    assert not ref.exists() and len(rows) == len(keys) and len(lp) == len(ranked)
    with gzip.open(ref, "wt", compresslevel=2) as f:
        json.dump(dict(rows=rows, lp=lp), f, separators=(",", ":"), allow_nan=False)
    rec = dict(
        config=cfg,
        job=job,
        gpu=torch.cuda.get_device_name(),
        head=git_head_sha(),
        n=len(rows),
        train=proof,
        decode=t2 - t1,
        probabilities=monotonic() - t2,
        elapsed=monotonic() - t,
        saved=sha256_file(ref),
    )
    save_json(done, rec)
    print(folder.name, len(rows), rec["elapsed"])


def args(test=False):
    cli = ArgumentParser()
    cli.add_argument("m", choices=d.p.READERS)
    cli.add_argument("arm", choices=d.ARMS)
    cli.add_argument("seed", type=int, choices=d.p.SEEDS)
    if test:
        cli.add_argument("--check", action="store_true")
    return vars(cli.parse_args())


if __name__ == "__main__":
    run(**args())
