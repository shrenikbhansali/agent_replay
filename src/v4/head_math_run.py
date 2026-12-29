"""Compare whole numerical replies with matched per-position distributions."""

from argparse import ArgumentParser
from time import monotonic
import gzip
import json
import os
from tiebench import sha256_file, save_json, git_head_sha, load_json
from . import head_math as d, once_run as base, mode_engine, math_generate, crossover


def station(m, arm, seed):
    assert arm in d.ARMS and seed in d.SEEDS and m in d.p.READERS
    proof = d.station(m)[0]
    assert d.source(m) == load_json(proof)["pinned"]
    cfg = dict(
        reader=m,
        arm=arm,
        seed=seed,
        recipe=sha256_file(proof),
        source=sha256_file(__file__),
        protocol=d.PLAN,
        batch=96,
        budget=20000,
        limit=2048,
        cap=96,
        probe=False,
    )
    return d.HOME / "fits" / f"{m}_{arm}_{seed}", cfg


def run(m, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(m, arm, seed)
    done = folder / "complete.json"
    if done.exists():
        assert load_json(done)["config"] == cfg
        return
    t = monotonic()
    pin, _, test = d.station(m)
    record = load_json(pin)
    assert sha256_file(test) == record["test"]
    queries = list(d.cache.decode(test))
    assert len(queries) == record["queries"]
    model, tok = math_generate.load_model(m)
    model, proof = mode_engine.fit(model, tok, cfg, d)
    assert proof["contract"] == record["schedules"][str(seed)][arm]
    model.eval()
    tok.padding_side = "left"
    with torch.inference_mode():
        t1 = monotonic()
        keys = [k for k, _, _ in queries]
        rows = crossover.infer(model, tok, keys, [w for _, w, _ in queries], cfg)
        t2 = monotonic()
        ranked = sorted((row for row in queries if row[2]), key=lambda z: -len(z[1]))
        net = model.base_model.model
        lp = base.token_paths(net, tok.pad_token_id, ranked)
        alt = d.p.v.mass(net, tok.pad_token_id, ranked[:24])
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
    cli.add_argument("seed", type=int, choices=d.SEEDS)
    if test:
        cli.add_argument("--check", action="store_true")
    return vars(cli.parse_args())


if __name__ == "__main__":
    run(**args())
