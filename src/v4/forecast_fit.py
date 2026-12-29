"""Change only the judge's letters. Students receive plain arithmetic demonstrations."""

from argparse import ArgumentParser
import os
import gzip
import json
from time import monotonic
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, git_head_sha
from . import (
    chooser as c,
    forecast_plan as letters,
    chooser_plan as p,
    trace_check,
    trace_optimizer,
    math_generate,
    crossover,
    name_run,
)
from .order_inputs import digest


def station(m, r, arm, s):
    file = letters.receipt(m, r)
    doc = load_json(file)
    assert doc["source"] == letters.source(m, r)
    assert arm in letters.ARMS and (m not in c.MAINS or arm == "BA")
    key = f"{m}_{r}_{arm}_{s}"
    cfg = dict(
        judge=m,
        reader=r,
        assignment=arm,
        seed=s,
        study=letters.PLAN,
        plan=sha256_file(file),
        training=doc["schedule"][str(s)][arm],
        code={
            x.__name__: sha256_file(x.__file__)
            for x in (
                c,
                letters,
                p,
                p.ck,
                p.d,
                trace_optimizer,
                name_run,
                math_generate,
                crossover,
            )
        },
        script=sha256_file(__file__),
        cap=96,
        limit=2048,
        batch=96,
        budget=20000,
        probe=False,
    )
    return letters.RAW / "fits" / key, letters.DIR / "checks" / (key + ".json"), cfg


def plan(cfg):
    m, r, s = cfg["judge"], cfg["reader"], cfg["seed"]
    tr, ev, ref, choices, signature = letters.data(m, r)
    assert signature == load_json(letters.receipt(m, r))["assignment"]
    rows, payload = p.prepare(tr, choices[cfg["assignment"]], s, "single", "Shared")
    assert payload == cfg["training"] and hx(ev) == ref["test"]
    return rows, ev


def run(m, r, arm, s):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    folder, _, cfg = station(m, r, arm, s)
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


def check(m, r, arm, s, verify=False):
    folder, result, cfg = station(m, r, arm, s)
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
        repo=letters.PLAN,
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
    q.add_argument("m", choices=letters.fc.ALL)
    q.add_argument("r", choices=p.WRITERS)
    q.add_argument("arm", choices=letters.ARMS)
    q.add_argument("s", type=int, choices=p.SEEDS)
    a = vars(q.parse_args())
    mode = a.pop("verb")
    if mode == "run":
        run(**a)
    else:
        check(**a, verify=mode == "verify")
