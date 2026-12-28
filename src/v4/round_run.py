"""Replicate frozen mirrored-expression fits on the separately frozen round-number test."""

from argparse import ArgumentParser
from time import monotonic
import gzip
import json
import os

from tiebench import hx, save_json, sha256_file, git_head_sha, load_json
from . import round_data as d, group_run as prior, mode_engine, math_generate, crossover


def station(m, dose, a, s):
    assert d.legal(m, dose, a, s)
    prev, cfg = prior.station(m, dose, a, s)
    evidence = load_json(d.BANK)["writer"][m]
    assert (
        evidence["source"] == d.sources(m)
        and sha256_file(d.table(m)) == evidence["archive"]
    )
    return d.LOCAL / "fits" / prev.name, dict(
        reader=m,
        arm=a,
        dose=dose,
        seed=s,
        previous=cfg,
        collection=sha256_file(d.BANK),
        plan=d.PLAN,
        implementation=sha256_file(__file__),
        batch=96,
        budget=20000,
        limit=2048,
        cap=96,
        probe=False,
    )


def run(m, dose, a, s):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(m, dose, a, s)
    done = folder / "complete.json"
    if done.exists():
        assert load_json(done)["config"] == cfg
        return
    start = monotonic()
    slots = list(d.pack.decode(d.table(m)))
    assert hx(slots) == load_json(d.BANK)["writer"][m]["input"]
    model, tok = math_generate.load_model(m)
    fitted = None
    if a != "base":
        model, fitted = mode_engine.fit(model, tok, cfg["previous"], prior)
    tok.padding_side = "left"
    model.eval()
    before = monotonic()
    keys, entries = map(list, zip(*slots))
    with torch.inference_mode():
        replies = crossover.infer(model, tok, keys, entries, cfg)
    job = os.environ["SLURM_JOB_ID"]
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / (job + ".json.gz")
    assert not src.exists() and len(slots) == len(replies)
    with gzip.open(src, "wt", compresslevel=2) as f:
        json.dump(replies, f, allow_nan=False, separators=(",", ":"))
    record = dict(
        job=job,
        head=git_head_sha(),
        gpu=torch.cuda.get_device_name(),
        config=cfg,
        train=fitted,
        output=sha256_file(src),
        n=len(replies),
        elapsed=monotonic() - start,
        decode=monotonic() - before,
    )
    save_json(done, record)
    print(folder.name, record["n"], record["elapsed"])


def options(check=False):
    a = ArgumentParser()
    a.add_argument("m", choices=d.READERS)
    a.add_argument("dose", type=int, choices=d.DOSE)
    a.add_argument("a", choices=d.ARMS)
    a.add_argument("s", type=int, choices=d.SEEDS)
    if check:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**options())
