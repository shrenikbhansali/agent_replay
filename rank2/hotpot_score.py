"""Crossed HotpotQA verdicts from the three fixed instruction judges, without grades.

CPU plan and verify use TAG plan and TAG verify. GPU workers use TAG,
TAG first, or TAG first stop with disjoint half-open block ranges.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from rank2 import hotpot_encode as e, direct_score as d, infer
from rank2.acquire import sha
from rank2.encode import BASE, sig
from rank2.rbench_encode import atomic


OUT = BASE / "hotpot/scores"
BLOCK = 32
SAMPLE = 48


def report(tag):
    return e.DIR / f"hotpot_score_{tag}.json"


def _code():
    return dict(code=sha(Path(__file__)), lm=sha(Path(d.__file__)),
                infer=sha(Path(infer.__file__)))


def schedule(tag, x, z):
    assert tag == z["tag"] and tag in e.TAGS and SAMPLE == 48
    assert d.TOKEN_LIMIT == {"q314": 32768, "ms24": 24576, "o332": 16384}
    length = np.diff(x["offset"])
    limit = d.TOKEN_LIMIT[tag]
    sched = list(infer.batches(length, limit))
    assert np.array_equal(np.sort(np.concatenate(sched)), np.arange(len(length)))
    rng = np.random.default_rng(e.SEED)
    samples = {}
    for slug, idx in e.rows(x, z["rows"]).items():
        unique = np.unique(x["ref"][idx])
        assert len(unique) == z["cells"][slug]["distinct"] >= SAMPLE
        samples[slug] = np.sort(rng.choice(unique, size=SAMPLE, replace=False)).astype("<i4")
    plan = dict(**_code(), tag=tag, tokens=len(x["tokens"]), unique=len(length),
                seed=e.SEED, precision="bfloat16", attention="sdpa", rows=z["rows"],
                limit=limit, block=BLOCK, batches=len(sched), schedule=infer.hobj(sched),
                samples={k: sig(v) for k, v in samples.items()},
                blocks=(len(sched)+BLOCK-1)//BLOCK)
    return plan, sched, samples


def setup(tag):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert tag in e.TAGS
    encoded = sha(e.target(tag))
    x, z = e.read(tag)
    plan, sched, samples = schedule(tag, x, z)
    assert encoded == sha(e.target(tag))
    plan["encoded"] = encoded
    return x, z, plan, sched, samples


def preflight(tag, model, x, z):
    assert tag in e.TAGS and z["tag"] == tag
    cfg = model.config
    assert cfg.max_position_embeddings >= e.CAP and x["tokens"].max() < cfg.vocab_size
    conf = z["tokenizer"]
    assert 0 <= conf["pad"] < cfg.vocab_size
    pos, neg = map(set, conf["labels"])
    assert pos and len(pos) == len(neg) and pos.isdisjoint(neg)
    assert min(pos | neg) >= 0 and max(pos | neg) < cfg.vocab_size


def _mark(path, record, create):
    """Publish once, even if two disjoint workers initialize together."""
    if create and not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w") as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.flush()
            try:
                os.link(f.name, path)
            except FileExistsError:
                pass
    assert path.is_file() and not path.is_symlink()
    return json.loads(path.read_bytes())


def _summary(x, z, out, samples, native):
    details, scores = {}, {}
    a, b = np.triu_indices(e.WIDTH, 1)
    shared = {}
    for slug, idx in e.rows(x, z["rows"]).items():
        ids = samples[slug]
        parity = d.check(x, out[ids], native[slug])
        refs = x["ref"][idx]
        block = out[refs]
        assert block.shape == (z["rows"], e.WIDTH, 2)
        same = refs[:, a] == refs[:, b]
        tied = block[:, a, 0] == block[:, b, 0]
        assert (tied | ~same).all()
        for prior, other in shared.items():
            equal = other == refs
            assert int(equal.sum()) == z["overlap"]["pairs"][prior+slug]["equal_positions"]
            assert np.array_equal(block[equal], out[other[equal]])
        shared[slug] = refs
        mass = block[:, :, 1]
        details[slug] = dict(signal=sig(block), parity=parity, native=len(ids),
                             same_input_pairs=int(same.sum()), other_tied_pairs=int((tied & ~same).sum()),
                             mean_mass=float(mass.mean()), median_mass=float(np.median(mass)),
                             below_half=int((mass < .5).sum()), **z["cells"][slug])
        scores[slug] = (block[:, :, 0].astype(float), x["raw"][idx])
    return scores, details


def run(tag, model, first, stop, x, z, plan, sched, samples, folder):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    writing = model is not None
    if stop is None:
        stop = plan["blocks"]
    assert 0 <= first < stop <= plan["blocks"]
    assert plan["block"] == BLOCK and plan["schedule"] == infer.hobj(sched)
    assert plan["samples"] == {k: sig(v) for k, v in samples.items()}
    if writing:
        preflight(tag, model, x, z)
        folder.mkdir(exist_ok=True, parents=True)
        print("plan", json.dumps(plan), "range", first, stop, flush=True)
    assert not folder.is_symlink()
    assert plan == _mark(folder/"plan.json", plan, writing)
    out = np.full((plan["unique"], 2), np.nan, dtype=np.float32)
    hashes, jobs, elapsed = {}, set(), 0.
    conf = z["tokenizer"]

    def obtain(name, ids, chunks, native=False):
        nonlocal elapsed
        path = folder / (name + ".npz")
        key = infer.hobj([plan, name])
        assert not path.is_symlink()
        if not path.exists():
            assert writing, f"Missing {name}"
            start = time.monotonic()
            values = np.concatenate([d.score(model, x, conf, g, native) for g in chunks])
            # The temporary checkpoint name is private to this worker. Never
            # expose a partial archive or overwrite a concurrent publication.
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                pending = Path(tmp) / path.name
                d.checkpoint(pending, ids, values, key, time.monotonic()-start)
                try:
                    os.link(pending, path)
                except FileExistsError:
                    pass
        assert not path.is_symlink()
        arr, job, seconds = d.stored(path, ids, key)
        assert arr.dtype == np.float32 and job.isdigit() and np.isfinite(seconds) and seconds >= 0
        if writing and native:
            print("native", tag, name, len(ids), round(seconds, 2), flush=True)
        hashes[path.name] = sha(path)
        jobs.add(job)
        elapsed += seconds
        return arr

    native = {}
    if first == 0:
        for slug, ids in samples.items():
            native[slug] = obtain("native_"+slug, ids, [[i] for i in ids], True)
    for j in range(first, stop):
        chunk = sched[j*BLOCK:(j+1)*BLOCK]
        ids = np.concatenate(chunk).astype("<i4")
        assert np.isnan(out[ids]).all()
        out[ids] = obtain(f"part{j:04d}", ids, chunk)
        if writing:
            print("block", tag, j, stop, plan["blocks"], round(elapsed, 2), flush=True)

    rec = dict(first=first, stop=stop, plan=plan, files=hashes, seconds=elapsed, jobs=sorted(jobs))
    if first != 0 or stop != plan["blocks"]:
        mark = folder / f"portion{first:04d}-{stop:04d}.json"
        assert _mark(mark, rec, writing) == rec
        print("PASS slice", tag, first, stop, plan["blocks"])
        return
    assert np.isfinite(out).all()
    assert {p.name for p in folder.glob("*.npz")} == set(hashes)
    scores, details = _summary(x, z, out, samples, native)
    rec.update(signal=sig(out), cells=details, overlap=z["overlap"])
    prev = _mark(folder/"complete.json", rec, True)
    for slug, value in details.items():
        saved = prev["cells"][slug]["parity"]
        assert saved.keys() == value["parity"].keys() and saved["pearson"] >= .98
        assert all(abs(v-saved[k]) < 1.e-9 for k, v in value["parity"].items())
        value["parity"] = saved
    assert prev == rec
    print("PASS full", tag, plan["blocks"], min(v["parity"]["pearson"] for v in details.values()))
    return scores, rec


def process(tag, model=None, first=0, stop=None):
    x, z, plan, sched, samples = setup(tag)
    result = run(tag, model, first, stop, x, z, plan, sched, samples, OUT/tag)
    assert all(plan[k] == v for k, v in _code().items())
    assert plan["encoded"] == sha(e.target(tag)) and z["pins"] == e.pins(tag)
    return result


def verified(tag):
    """Read all six score banks only after the CPU report is promoted."""
    scores, rec = process(tag)
    assert json.loads(report(tag).read_bytes()) == rec
    return scores


def main(tag, *args):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert tag in e.TAGS
    os.umask(0o077)
    if args == ("verify",):
        dest = e.enroll.s.prev.private() / report(tag).name
        _, rec = process(tag)
        atomic(dest, rec)
        print("verified", tag, json.dumps(rec["cells"]), rec["jobs"], rec["seconds"])
    elif args == ("plan",):
        print(json.dumps(setup(tag)[2]))
    else:
        assert len(args) <= 2
        parts = list(map(int, args))
        import torch
        import transformers
        torch.manual_seed(e.SEED)
        with torch.inference_mode():
            model = d.model_for(tag, json.loads(d.manifest(tag).read_bytes()))
            process(tag, model, *parts)
            print("peak", torch.cuda.max_memory_allocated(), torch.__version__, transformers.__version__)


if __name__ == "__main__":
    main(*sys.argv[1:])
