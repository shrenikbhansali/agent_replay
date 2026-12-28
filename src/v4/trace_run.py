"""Train a writer once and score every original question, including invalid proposals."""

from argparse import ArgumentParser
import gzip
import json
import os
from time import monotonic

from tiebench import load_json, save_json, sha256_file, git_head_sha
from . import trace_data as d, math_generate, trace_optimizer, crossover, name_run


def station(reader, arm, seed):
    assert d.valid(reader, arm, seed)
    ref = load_json(d.path(reader)[1])
    assert ref["data"] == d.sources(reader) and ref["reader"] == reader
    return d.RAW / "fits" / f"{reader}_{arm}_{seed}", dict(
        reader=reader,
        arm=arm,
        seed=seed,
        plan=d.PLAN,
        pack=sha256_file(d.path(reader)[1]),
        code={
            k.__name__: sha256_file(k.__file__)
            for k in (d, trace_optimizer, name_run, crossover, math_generate)
        },
        run=sha256_file(__file__),
        cap=96,
        batch=96 if reader != "q314" else 64,
        limit=2048,
        budget=20000 if reader != "q314" else 14000,
        probe=False,
    )


def run(reader, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    target, cfg = station(reader, arm, seed)
    end = target / "complete.json"
    if end.exists():
        assert load_json(end)["config"] == cfg
        return
    job = os.environ["SLURM_JOB_ID"]
    t = monotonic()
    tr, ev, ref = d.load(reader)
    rows, proof = d.assign(tr, seed, arm)
    assert proof == ref["arms"][str(seed)][arm]
    model, tok = math_generate.load_model(reader)
    model, stats = trace_optimizer.fit(model, tok, rows, proof, seed, name_run.weights)
    t2 = monotonic()
    tok.padding_side = "left"
    values = crossover.infer(model, tok, [i for i, q in ev], [q for i, q in ev], cfg)
    target.mkdir(parents=True, exist_ok=True)
    dest = target / (job + ".json.gz")
    assert not dest.exists()
    with gzip.open(dest, "wt", compresslevel=3) as f:
        json.dump(values, f, allow_nan=False, separators=(",", ":"))
    record = dict(
        config=cfg,
        train=stats,
        job=job,
        source=git_head_sha(),
        outputs=sha256_file(dest),
        n=len(ev),
        seconds=monotonic() - t,
        inference=monotonic() - t2,
        gpu=torch.cuda.get_device_name(),
    )
    save_json(end, record)
    print("saved", target.name, record["seconds"])


def args(check=False):
    p = ArgumentParser()
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("arm", choices=d.FITS)
    p.add_argument("seed", type=int, choices=d.SEEDS)
    if check:
        p.add_argument("--check", action="store_true")
    return vars(p.parse_args())


if __name__ == "__main__":
    run(**args())
