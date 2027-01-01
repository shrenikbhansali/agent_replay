"""Train on one signed-advice assignment and preserve the adapter for transfer."""

import argparse
import os
from time import monotonic
from tiebench import git_head_sha, hx, load_json, save_json, sha256_file
from . import (
    signed_advice as a,
    suggestion_data as d,
    trace_optimizer,
    name_run,
    math_generate,
    crossover,
)


def station(reader, source, arm, seed):
    assert reader in d.READERS and arm in a.ARMS[source] and seed in a.SEEDS
    return a.HOME / "fits" / f"{reader}-{source}-{arm}-{seed}"


def config(reader, source, arm, seed, ref, proof):
    return dict(
        reader=reader,
        source=source,
        arm=arm,
        seed=seed,
        plan=sha256_file(a.PLAN),
        pack=hx(ref),
        proof=proof,
        modules={
            m.__name__: sha256_file(m.__file__)
            for m in (a, d, d.gate, trace_optimizer, name_run, math_generate, crossover)
        },
        program=sha256_file(__file__),
        cap=96,
        batch=96,
        limit=2048,
        budget=20000,
        probe=False,
    )


def run(reader, source, arm, seed):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    target = station(reader, source, arm, seed)
    assert not (target / "complete.json").exists()
    job = os.environ["SLURM_JOB_ID"]
    tr, ev, ref = d.load(reader)
    grid = a.joint(source)
    if arm == "mention":
        tr["sole"] = a.add_mentions(reader, tr["sole"])
    rows, proof = a.assign(tr["sole"], source, arm, seed, grid)
    freeze = load_json(a.FREEZE)
    assert freeze["protocol"] == sha256_file(a.PLAN)
    assert freeze["assignment"] == sha256_file(a.__file__)
    assert freeze["packs"][reader]["pack"] == hx(ref)
    assert proof == freeze["packs"][reader][source][str(seed)][arm]
    cfg = config(reader, source, arm, seed, ref, proof)
    model, tok = math_generate.load_model(reader)
    model, fit = trace_optimizer.fit(model, tok, rows, proof, seed, name_run.weights)
    assert fit["contract"] == proof
    folder = target / job
    folder.mkdir(exist_ok=False, parents=True)
    model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    saved = {
        f: sha256_file(folder / f)
        for f in ("adapter_config.json", "adapter_model.safetensors")
    }
    model.eval()
    tok.padding_side = "left"
    t = monotonic()
    values = []
    if seed in a.SEEDS[:5]:
        values = crossover.infer(
            model, tok, [k for k, _ in ev], [v for _, v in ev], cfg
        )
        assert len(values) == ref["n"]
    path = folder / "values.gz"
    d.td.cache.write(path, values)
    rec = dict(
        config=cfg,
        train=fit,
        job=job,
        commit=git_head_sha(),
        adapter=saved,
        outputs=sha256_file(path),
        n=len(values),
        seconds=monotonic() - start,
        inference=monotonic() - t,
        gpu=torch.cuda.get_device_name(),
    )
    save_json(target / "complete.json", rec)
    print("saved", target.name, rec["seconds"])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=d.READERS)
    p.add_argument("source", choices=a.ARMS)
    p.add_argument("arm")
    p.add_argument("seed", type=int, choices=a.SEEDS)
    run(**vars(p.parse_args()))
