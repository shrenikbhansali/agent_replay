"""Replay a single frozen adapter on all distinct order and boundary combinations."""

from argparse import ArgumentParser
import gzip
import json
import os
from time import monotonic
from tiebench import load_json, save_json, sha256_file, git_head_sha, hx
from . import line_data as d, mode_engine, math_generate


def station(m, arm, seed):
    assert m in d.p.READERS and arm in d.ARMS and seed in d.SEEDS
    original, cfg = d.parent.station(m, arm, seed)
    prior = original / "complete.json"
    old = load_json(prior)
    assert old["config"] == cfg
    record = d.paths(m)[1]
    assert load_json(record)["meta"] == d.meta(m)
    return d.HOME / "fits" / original.name, dict(
        previous=sha256_file(prior),
        original=cfg,
        inventory=sha256_file(record),
        program=sha256_file(__file__),
        plan=d.PLAN,
        original_job=old["job"],
    )


def run(m, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    now = monotonic()
    folder, plan = station(m, arm, seed)
    done = folder / "complete.json"
    if done.exists():
        assert load_json(done)["config"] == plan
        return
    data, table = d.read(m)
    cases = []
    prompts = []
    keys = []
    for t, i, g, flags, other, idx, xx in data:
        cases.append(i)
        for j, x in enumerate(xx):
            keys.append(i + "#" + str(j))
            prompts.append(x)
    assert table["questions"] == hx(cases) and len(keys) == len(set(keys)) == table["n"]
    model, tok = math_generate.load_model(m)
    model, train = mode_engine.fit(model, tok, plan["original"], d.parent)
    loc, _ = d.parent.station(m, arm, seed)
    frozen = load_json(loc / "complete.json")["train"]
    assert (
        train["initial"] == frozen["initial"]
        and train["contract"] == frozen["contract"]
    )
    same = train["final"] == frozen["final"]
    model.eval()
    tok.padding_side = "left"
    start = monotonic()
    with torch.inference_mode():
        rows = d.parent.infer(model, tok, keys, prompts, plan["original"])
    assert len(rows) == len(keys)
    folder.mkdir(parents=True, exist_ok=True)
    job = os.environ["SLURM_JOB_ID"]
    dest = folder / (job + ".json.gz")
    with gzip.open(dest, "xt", compresslevel=2) as stream:
        json.dump(rows, stream, allow_nan=False, separators=(",", ":"))
    save_json(
        done,
        dict(
            job=job,
            config=plan,
            head=git_head_sha(),
            train=train,
            same=same,
            n=len(rows),
            gpu=torch.cuda.get_device_name(),
            file=sha256_file(dest),
            seconds=monotonic() - now,
            decode=monotonic() - start,
        ),
    )
    print(m, arm, seed, len(rows), same)


def cli(extra=False):
    c = ArgumentParser()
    c.add_argument("m", choices=d.p.READERS)
    c.add_argument("arm", choices=d.ARMS)
    c.add_argument("seed", type=int, choices=d.SEEDS)
    if extra:
        c.add_argument("--check", action="store_true")
    return vars(c.parse_args())


if __name__ == "__main__":
    run(**cli())
