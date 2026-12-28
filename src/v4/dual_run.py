"""Transfer one-operation prompts across paired presentations and ordinary one-trace training."""

from argparse import ArgumentParser
from time import monotonic
import gzip
import json
import os
from tiebench import sha256_file, save_json, git_head_sha, load_json, hx
from . import (
    once as d,
    once_run as parent,
    dual_prompts as dual,
    mode_engine,
    math_generate,
    crossover,
    name_run,
    trace_data as single,
    trace_optimizer,
    trace_run,
)
from .once_run import token_paths


def station(reader, arm, seed):
    _, cfg = parent.station(reader, "sym", d.SEEDS[0])
    ordinary = arm in dual.SINGLE
    if ordinary:
        _, settings = trace_run.station(reader, arm, seed)
        receipt = single.path(reader)[1]
    else:
        assert arm in dual.ARMS and seed in dual.SEEDS
        settings = dict(reader=reader, arm=arm, seed=seed)
        receipt = dual.paths(reader)[1]
    assert sha256_file(dual.PLAN) == dual.LOCK
    return dual.LOCAL / "fits" / f"{reader}_{arm}_{seed}", dict(
        cache=cfg["cache"],
        original=cfg["original"],
        training=settings,
        parent=sha256_file(parent.__file__),
        run=sha256_file(__file__),
        plan=dual.LOCK,
        design=sha256_file(dual.__file__),
        pack=sha256_file(receipt),
        single=ordinary,
    )


def teacher(reader, arm, seed):
    if arm in dual.SINGLE:
        return load_json(single.path(reader)[1])["arms"][str(seed)][arm]
    return load_json(dual.paths(reader)[1])["schedules"][str(seed)]


def run(reader, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, cfg = station(reader, arm, seed)
    done = folder / "complete.json"
    if done.exists():
        assert load_json(done)["config"] == cfg
        return
    t = monotonic()
    model, tok = math_generate.load_model(reader)
    bank = load_json(d.BANK)
    examples, info = d.materials()
    queries, meta = d.encoded(tok, reader, examples)
    assert (
        hx(examples) == bank["examples"]
        and info == bank["census"]
        and meta == bank["model"][reader]
    )
    if cfg["single"]:
        train, _, meta = single.load(reader)
        seq, proof = single.assign(train, seed, arm)
        assert proof == meta["arms"][str(seed)][arm]
        model, trained = trace_optimizer.fit(
            model, tok, seq, proof, seed, name_run.weights
        )
    else:
        model, trained = mode_engine.fit(model, tok, cfg["training"], dual)
    assert trained["contract"] == teacher(reader, arm, seed)
    model.eval()
    tok.padding_side = "left"
    job = os.environ["SLURM_JOB_ID"]
    t1 = monotonic()
    with torch.inference_mode():
        keys = [q[0] for q in queries]
        rows = crossover.infer(
            model, tok, keys, [q[1] for q in queries], cfg["original"]
        )
        t2 = monotonic()
        ranked = sorted(queries, key=lambda x: -len(x[1]))
        base = model.base_model.model
        lp = token_paths(base, tok.pad_token_id, ranked)
        alt = d.v.mass(base, tok.pad_token_id, ranked[:24])
        assert (
            max(
                abs(sum(lp[k][i]) - logp)
                for k, y in alt.items()
                for i, logp in enumerate(y)
            )
            < 1e-5
        )
    folder.mkdir(parents=True, exist_ok=True)
    ref = folder / (job + ".json.gz")
    assert not ref.exists() and set(lp) == set(keys) and len(rows) == len(queries)
    with gzip.open(ref, "wt", compresslevel=2) as f:
        json.dump(dict(rows=rows, lp=lp), f, separators=(",", ":"), allow_nan=False)
    receipt = dict(
        config=cfg,
        job=job,
        head=git_head_sha(),
        gpu=torch.cuda.get_device_name(),
        train=trained,
        decode=t2 - t1,
        probabilities=monotonic() - t2,
        elapsed=monotonic() - t,
        saved=sha256_file(ref),
        n=len(rows),
    )
    save_json(done, receipt)
    print("completed", folder.name, receipt["elapsed"])


def args(check=False):
    a = ArgumentParser()
    a.add_argument("reader", choices=d.MODELS)
    a.add_argument("arm", choices=dual.ARMS + dual.SINGLE)
    a.add_argument("seed", type=int, choices=dual.SEEDS + single.SEEDS)
    if check:
        a.add_argument("--check", action="store_true")
    return vars(a.parse_args())


if __name__ == "__main__":
    run(**args())
