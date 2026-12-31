"""Grade-free RAGTruth scoring. CPU plan/verify or disjoint GPU block ranges."""
from pathlib import Path
import json
import os
import sys
import tempfile
import time

import numpy as np

from rank2 import ground_encode as e, direct_score as d, infer
from rank2.acquire import sha
from rank2.encode import BASE, sig
from rank2.rbench_encode import atomic
from v4 import style_score

OUT = BASE / "ground/scores"
BLOCK = 32


def report(tag):
    return e.DIR / f"ground_score_{tag}.json"


def schedule(tag, x, z):
    assert tag == z["tag"] and tag in e.TAGS
    lengths = np.diff(x["offset"])
    limit = d.TOKEN_LIMIT.get(tag, 32768)
    sched = list(infer.batches(lengths, limit))
    assert np.array_equal(np.sort(np.concatenate(sched)), np.arange(len(lengths)))
    rng = np.random.default_rng(e.SEED)
    samples = {}
    for slug, idx in e.rows(x, z["rows"]).items():
        unique = np.unique(x["ref"][idx])
        assert len(unique) == z["cells"][slug]["distinct"] >= 48
        samples[slug] = np.sort(rng.choice(unique, size=48, replace=False)).astype("<i4")
    plan = dict(code=sha(Path(__file__)), infer=sha(Path(infer.__file__)),
                lm=sha(Path(d.__file__)), head=sha(Path(style_score.__file__)),
                tag=tag, tokens=len(x["tokens"]), unique=len(lengths), seed=e.SEED,
                limit=limit, block=BLOCK, batches=len(sched), schedule=infer.hobj(sched),
                samples={k: sig(v) for k, v in samples.items()},
                blocks=(len(sched)+BLOCK-1)//BLOCK)
    return plan, sched, samples


def preflight(tag, model, x, z):
    """Set Tülu's missing config pad from its locked tokenizer before either path."""
    cfg = model.config
    assert x["tokens"].max() < cfg.vocab_size
    conf = z["tokenizer"]
    pad = conf["pad"]
    assert 0 <= pad < cfg.vocab_size
    if tag in e.DIRECT:
        pos, neg = map(set, conf["labels"])
        assert pos and len(pos) == len(neg) and pos.isdisjoint(neg)
        assert min(pos | neg) >= 0 and max(pos | neg) < cfg.vocab_size
        return
    assert tag in e.REWARDS and z["token"]["pad"] == pad
    assert (x["tokens"][x["offset"][1:] - 1] != pad).all()
    if tag == "tulu":
        assert pad == e.TULU_PAD and cfg.pad_token_id is None
        cfg.pad_token_id = pad
    assert cfg.pad_token_id == pad


def forward(tag, model, x, conf, ids, native=False):
    if tag in e.DIRECT:
        return d.score(model, x, conf, ids, native)
    assert tag in e.REWARDS and conf["pad"] == model.config.pad_token_id
    s = style_score.score(model, x, ids, native)
    return np.column_stack([s, np.zeros_like(s)])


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


def process(tag, model=None, first=0, stop=None):
    return run(tag, model, first, stop, *setup(tag), OUT/tag)


def _plan(folder, plan):
    # Two workers starting disjoint ranges may arrive together.
    path = folder / "plan.json"
    if path.exists():
        return
    with tempfile.NamedTemporaryFile(dir=folder, mode="w") as f:
        json.dump(plan, f, indent=2, allow_nan=False)
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            pass


def run(tag, model, first, stop, x, z, plan, sched, samples, folder):
    writing = model is not None
    if stop is None:
        stop = plan["blocks"]
    assert 0 <= first < stop <= plan["blocks"]
    if writing:
        preflight(tag, model, x, z)
        folder.mkdir(exist_ok=True, parents=True)
        _plan(folder, plan)
    assert plan == json.loads((folder/"plan.json").read_bytes())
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
            values = np.concatenate([forward(tag, model, x, conf, g, native) for g in chunks])
            d.checkpoint(path, ids, values, key, time.monotonic()-start)
        arr, job, seconds = d.stored(path, ids, key)
        assert arr.dtype == np.float32 and np.isfinite(seconds) and seconds >= 0
        if tag in e.REWARDS:
            assert (arr[:, 1] == 0).all()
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
        if writing and not mark.exists():
            atomic(mark, rec)
        assert json.loads(mark.read_bytes()) == rec
        print("PASS slice", tag, first, stop, plan["blocks"])
        return
    assert np.isfinite(out).all()
    assert {p.name for p in folder.glob("*.npz")} == set(hashes)
    details, scores = {}, {}
    a, b = np.triu_indices(e.WIDTH, 1)
    for slug, idx in e.rows(x, z["rows"]).items():
        ids = samples[slug]
        parity = d.check(x, out[ids], native[slug])
        refs = x["ref"][idx]
        block = out[refs]
        assert block.shape == (z["rows"], e.WIDTH, 2)
        same = refs[:, a] == refs[:, b]
        tied = block[:, a, 0] == block[:, b, 0]
        assert (tied | ~same).all()
        details[slug] = dict(signal=sig(block), parity=parity, same_input_pairs=int(same.sum()),
                             other_tied_pairs=int((tied & ~same).sum()), **z["cells"][slug])
        if tag in e.DIRECT:
            mass = block[:, :, 1]
            details[slug].update(mean_mass=float(mass.mean()), median_mass=float(np.median(mass)),
                                 below_half=int((mass < .5).sum()))
        scores[slug] = (block[:, :, 0].astype(float), x["raw"][idx])
    rec.update(signal=sig(out), cells=details)
    mark = folder / "complete.json"
    if not mark.exists():
        atomic(mark, rec)
    else:
        prev = json.loads(mark.read_bytes())
        for slug, value in details.items():
            saved = prev["cells"][slug]["parity"]
            assert saved.keys() == value["parity"].keys() and saved["pearson"] >= .98
            assert all(abs(v-saved[k]) < 1.e-9 for k, v in value["parity"].items())
            value["parity"] = saved
        assert prev == rec
    print("PASS full", tag, plan["blocks"], min(v["parity"]["pearson"] for v in details.values()))
    return scores, rec


def main(tag, *args):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert tag in e.TAGS
    os.umask(0o077)
    if args == ("verify",):
        dest = e.private() / report(tag).name
        _, rec = process(tag)
        atomic(dest, rec)
    elif args == ("plan",):
        print(json.dumps(setup(tag)[2]))
    else:
        assert len(args) <= 2
        parts = list(map(int, args))
        import torch
        import transformers
        torch.manual_seed(e.SEED)
        with torch.inference_mode():
            if tag in e.DIRECT:
                model = d.model_for(tag, json.loads(d.manifest(tag).read_bytes()))
            else:
                model = infer.load_model(tag)
            process(tag, model, *parts)
            print("peak", torch.cuda.max_memory_allocated(), torch.__version__, transformers.__version__)


if __name__ == "__main__":
    main(*sys.argv[1:])
