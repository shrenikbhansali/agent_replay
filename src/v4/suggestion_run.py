"""Single GPU worker, no model choice or output selection. Raw replies stay private."""

import argparse
import os
from time import monotonic

from tiebench import load_json, save_json, sha256_file, git_head_sha, hx
from . import suggestion_data as d, trace_optimizer, name_run, crossover, math_generate


def station(reader, source, arm, seed, ref):
    assert reader == ref["reader"] and reader in d.READERS
    assert ref["source"] == d.sources(reader)
    proof = None
    if source == "base":
        assert arm == "base" and seed == 0
    else:
        assert source in d.SOURCES and seed in d.SEEDS
        if source == "tie":
            proof = ref["schedule"][str(seed)][arm]
        else:
            meta = load_json(d.HOME / f"{reader}-{source}.json")
            assert meta["pack"] == hx(ref)
            assert meta["gate"] == sha256_file(d.gate.path(source))
            assert load_json(d.gate.path(source))["release"]
            proof = meta["schedule"][str(seed)][arm]
    target = d.HOME / "fits" / f"{reader}-{source}-{arm}-{seed}"
    cfg = dict(
        reader=reader,
        source=source,
        arm=arm,
        seed=seed,
        plan=d.gate.PLAN,
        pack=hx(ref),
        proof=proof,
        program=sha256_file(__file__),
        modules={
            m.__name__: sha256_file(m.__file__)
            for m in (trace_optimizer, name_run, crossover, math_generate, d, d.gate)
        },
        cap=96,
        batch=96,
        limit=2048,
        budget=20000,
        probe=False,
    )
    return target, cfg


def assignment(tr, source, arm, seed):
    pool = "tie" if source == "tie" else "sole"
    grid = None if source == "tie" else d.gate.accepted(source)
    return d.assign(tr[pool], source, arm, seed, grid)


def run(reader, source, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    tr, ev, ref = d.load(reader)
    target, cfg = station(reader, source, arm, seed, ref)
    job = os.environ["SLURM_JOB_ID"]
    end = target / "complete.json"
    assert not end.exists()
    if cfg["proof"]:
        rows, proof = assignment(tr, source, arm, seed)
        assert proof == cfg["proof"]
    model, tok = math_generate.load_model(reader)
    stats = None
    if cfg["proof"]:
        model, stats = trace_optimizer.fit(
            model, tok, rows, proof, seed, name_run.weights
        )
    tok.padding_side = "left"
    model.eval()
    t2 = monotonic()
    values = crossover.infer(model, tok, [k for k, v in ev], [v for k, v in ev], cfg)
    assert len(values) == ref["n"]
    dest = target / f"{job}.gz"
    d.td.cache.write(dest, values)
    rec = dict(
        config=cfg,
        train=stats,
        job=job,
        commit=git_head_sha(),
        outputs=sha256_file(dest),
        n=len(values),
        seconds=monotonic() - start,
        inference=monotonic() - t2,
        gpu=torch.cuda.get_device_name(),
    )
    save_json(end, rec)
    print("saved", target.name, rec["seconds"])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("reader", choices=d.READERS)
    cli.add_argument("source", choices=("base", *d.SOURCES))
    cli.add_argument("arm", choices=("base", *d.LOGGED, *d.TIES))
    cli.add_argument("seed", type=int)
    run(**vars(cli.parse_args()))
