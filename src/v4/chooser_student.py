"""Fully supervised writers whose display can be shared with the chooser or resampled."""

from argparse import ArgumentParser
import os
import gzip
import json
from time import monotonic
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, git_head_sha
from . import (
    chooser as c,
    chooser_plan as p,
    trace_check,
    trace_optimizer,
    math_generate,
    crossover,
    name_run,
)
from .order_inputs import digest


def label(m, r, kind, arm, s):
    assert (
        m in c.MAINS
        and r in p.WRITERS
        and kind in p.KINDS
        and arm in p.ARMS
        and s in p.SEEDS
    )
    return f"{m}_{r}_{kind}_{arm}_{s}"


def station(m, r, kind, arm, s):
    roster = p.receipt(m, r)
    ref = load_json(roster)
    assert ref["source"] == p.origin(m, r)
    key = label(m, r, kind, arm, s)
    cfg = dict(
        judge=m,
        reader=r,
        experiment=kind,
        assignment=arm,
        seed=s,
        study=c.LOCK,
        plan=sha256_file(roster),
        training=ref["training"][kind + "_" + str(s)][arm],
        code={
            a.__name__: sha256_file(a.__file__)
            for a in [
                c,
                p,
                p.ck,
                p.d,
                trace_optimizer,
                name_run,
                math_generate,
                crossover,
            ]
        },
        script=sha256_file(__file__),
        pos=ref["sign"],
        cap=96,
        limit=2048,
        batch=96,
        budget=20000,
        probe=False,
    )
    return c.RAW / "fits" / key, c.DIR / "checks" / (key + ".json"), cfg


def plan(cfg):
    m, r, s = cfg["judge"], cfg["reader"], cfg["seed"]
    tr, ev, ref, choices, audit = p.data(m, r)
    rows, payload = p.prepare(tr, choices, s, cfg["experiment"], cfg["assignment"])
    assert payload == cfg["training"]
    assert hx(ev) == load_json(p.receipt(m, r))["test"] == ref["test"]
    return rows, ev


def run(m, r, kind, arm, s):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, _, cfg = station(m, r, kind, arm, s)
    end = folder / "complete.json"
    if end.exists():
        assert load_json(end)["config"] == cfg
        return
    stamp = os.environ["SLURM_JOB_ID"]
    start = monotonic()
    rows, ev = plan(cfg)
    model, tok = math_generate.load_model(r)
    model, stat = trace_optimizer.fit(
        model, tok, rows, cfg["training"], s, name_run.weights
    )
    assert stat["contract"] == cfg["training"]
    call = monotonic()
    tok.padding_side = "left"
    data = crossover.infer(model, tok, [i for i, q in ev], [q for i, q in ev], cfg)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (stamp + ".json.gz")
    with gzip.open(target, "xt", compresslevel=3) as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
    out = dict(
        config=cfg,
        job=stamp,
        git=git_head_sha(),
        train=stat,
        generations=sha256_file(target),
        count=len(data),
        elapsed=monotonic() - start,
        generation=monotonic() - call,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        peak=int(torch.cuda.max_memory_allocated()),
    )
    save_json(end, out)
    print(folder.name, len(data), out["elapsed"])


def check(m, r, kind, arm, s, verify=False):
    folder, result, cfg = station(m, r, kind, arm, s)
    end = folder / "complete.json"
    doc = load_json(end)
    job = os.environ["SLURM_JOB_ID"]
    assert doc["config"] == cfg and doc["job"] != job
    _, ev = plan(cfg)
    stat = doc["train"]
    assert stat["initial"] != stat["final"] and stat["contract"] == cfg["training"]
    assert len(stat["losses"]) == cfg["training"]["steps"]
    assert all(x >= 0 and np.isfinite(x) for x in stat["losses"])
    path = folder / (doc["job"] + ".json.gz")
    assert sha256_file(path) == doc["generations"]
    with gzip.open(path, "rt") as stream:
        answers = json.load(stream)
    bucket = {}
    for (idx, expected), row in zip(ev, answers, strict=True):
        assert idx == row["id"] and idx not in bucket
        assert len(expected) == row["n_in"] and 0 < row["n_out"] <= 96
        assert row["ended"] or row["n_out"] == 96
        bucket[idx] = row
    assert len(bucket) == doc["count"] == 16058
    data, summary = trace_check.analysis(bucket, r, s)
    raw = folder / "scores.npz"
    serial = {key: x.astype(np.uint8) for key, x in data.items()}
    assert all(
        np.array_equal(x, serial[key]) and np.isin(x, [0, 1]).all()
        for key, x in data.items()
    )
    if not raw.exists() and not verify:
        np.savez_compressed(raw, **serial)
    with np.load(raw, allow_pickle=False) as saved:
        assert digest(saved) == digest(serial)
    record = dict(
        key=folder.name,
        job=doc["job"],
        record=sha256_file(end),
        plan=cfg["plan"],
        repo=c.LOCK,
        score=sha256_file(raw),
        arrays=digest(serial),
        initial=stat["initial"],
        final=stat["final"],
        summary=summary,
        grading=[sha256_file(x.__file__) for x in (trace_check, trace_check.grader)],
    )
    if not result.exists() and not verify:
        save_json(result, dict(**record, checked=job))
    saved = load_json(result)
    assert saved.pop("checked") != doc["job"] and saved == record
    print("checked", folder.name, len(bucket), flush=True)


if __name__ == "__main__":
    q = ArgumentParser()
    q.add_argument("verb", choices=("run", "grade", "verify"))
    q.add_argument("m", choices=c.MAINS)
    q.add_argument("r", choices=p.WRITERS)
    q.add_argument("kind", choices=p.KINDS)
    q.add_argument("arm", choices=p.ARMS)
    q.add_argument("s", type=int, choices=p.SEEDS)
    a = vars(q.parse_args())
    mode = a.pop("verb")
    if mode == "run":
        run(**a)
    else:
        check(**a, verify=mode == "verify")
