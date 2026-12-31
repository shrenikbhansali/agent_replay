"""Encode protected and unrestricted shuffles once per unique rendered input."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from rank2 import bag_stage as stage, direct_encode as lm, helm_encode as original
from rank2.acquire import ROOT, sha
from rank2.encode import BASE, CAP, sig
from rank2.rbench_encode import atomic


DIR = stage.DIR
HOME = BASE / "bag/tokens"
SUITES, WIDTH = stage.SUITES, stage.WIDTH
DIRECT = TAGS = original.DIRECT
GOAL, SEED = original.GOAL, original.SEED


def target(tag):
    return DIR / f"bag_enc_{tag}.json"


def pins(tag):
    assert tag in TAGS == ["ms24", "o332", "q314"]
    assert SEED == 2026123181 and WIDTH == 31 and SUITES == ["b", "u"] and CAP == 8192
    paths = [Path(__file__).resolve(), stage.MANIFEST, Path(original.__file__),
             original.target(tag), ROOT / "rank2/rbench_encode.py"]
    return {**stage.pins(), **original.pins(tag),
            **{str(p.resolve().relative_to(ROOT)): sha(p) for p in paths}}


def rows(x, n):
    assert x["ref"].shape == (len(SUITES)*n, WIDTH)
    return {slug: slice(j*n, (j+1)*n) for j, slug in enumerate(SUITES)}


def cells(x, n):
    result = {}
    for slug, idx in rows(x, n).items():
        raw = x["raw"][idx]
        result[slug] = dict(distinct=len(np.unique(x["ref"][idx])),
                            clipped=int((raw > CAP).sum()),
                            affected=int((raw > CAP).any(axis=1).sum()),
                            raw_max=int(raw.max()))
    return result


def overlap(x, n):
    b, u = np.split(x["ref"], 2)
    assert b.shape == u.shape == (n, WIDTH)
    return dict(distinct_shared=len(np.intersect1d(b, u)),
                equal_positions=int((b == u).sum()), equal_rows=int((b == u).all(1).sum()))


def validate(x, z):
    token, n = z["token"], z["rows"]
    assert n == stage.ROWS and z["systems"] == stage.MODELS
    assert set(x) == {"tokens", "offset", "ref", "raw"}
    assert all(a.dtype.kind in "iu" for a in x.values())
    assert token["sig"] == {k: sig(a) for k, a in x.items()}
    assert x["tokens"].ndim == x["offset"].ndim == 1
    assert x["offset"][0] == 0 and x["offset"][-1] == len(x["tokens"]) == token["tokens"]
    lengths = np.diff(x["offset"])
    assert (lengths > 0).all() and lengths.max() <= CAP and x["tokens"].min() >= 0
    assert token["unique"] == len(lengths)
    assert np.array_equal(np.unique(x["ref"]), np.arange(len(lengths)))
    assert x["raw"].shape == x["ref"].shape == (len(SUITES)*n, WIDTH)
    assert token["rows"] == len(x["ref"]) and token["slots"] == x["ref"].size
    assert np.array_equal(lengths[x["ref"]], np.minimum(x["raw"], CAP))
    assert token["truncated"] == int((x["raw"] > CAP).sum())
    assert token["affected"] == int((x["raw"] > CAP).any(axis=1).sum())
    assert z["cells"] == cells(x, n) and z["overlap"] == overlap(x, n)
    assert sum(v["distinct"] for v in z["cells"].values()) == len(lengths)+z["overlap"]["distinct_shared"]


def read(tag):
    """Check a promoted encoding and its private arrays without loading tokenizers."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert tag in TAGS
    z = json.loads(target(tag).read_bytes())
    assert z["tag"] == tag and z["order"] == SUITES and z["pins"] == pins(tag)
    ref = json.loads(original.target(tag).read_bytes())
    assert ref["tag"] == tag and ref["tokenizer"] == z["tokenizer"] and ref["rows"] == z["rows"]
    p = HOME / tag / "all.npz"
    assert not p.is_symlink() and sha(p) == z["file"]
    with np.load(p, allow_pickle=False) as f:
        x = dict(f)
    validate(x, z)
    return x, z


def encode(tag, merged):
    ref = json.loads(original.target(tag).read_bytes())
    assert ref["tag"] == tag and ref["rows"] == stage.ROWS and ref["pins"] == original.pins(tag)
    model = json.loads(lm.manifest(tag).read_bytes())
    assert model["tag"] == tag and model["model"]["repo"] == lm.MODELS[tag][0]
    assert model["code"] == sha(Path(lm.__file__)) and model["plan"] == sha(lm.PLAN)
    home = lm.verify(tag, model)
    tok, config = lm.tokenizer(tag)
    assert config == model["tokenizer"] == ref["tokenizer"]
    # The upstream tokenizer iterates path.open() directly.
    class Bank:
        def open(self):
            with merged.open(encoding="utf-8") as stream:
                yield from stream
    x, token = lm.tokenize(tag, tok, Bank(), GOAL)
    cfg = json.loads((home / "config.json").read_bytes())
    assert cfg["max_position_embeddings"] >= CAP and x["tokens"].max() < cfg["vocab_size"]
    assert 0 <= config["pad"] < cfg["vocab_size"]
    return x, token, config


def main(tag):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.umask(0o077)
    os.environ["RAYON_NUM_THREADS"] = os.environ.get("SLURM_CPUS_PER_TASK", "2")
    import transformers
    import tokenizers
    source_pins = pins(tag)
    report, _ = stage.enrollment()
    dest = stage.private()
    n = report["suites"]["b"]["rows"]
    with tempfile.NamedTemporaryFile(dir=dest, suffix=".jsonl") as temp:
        for slug in SUITES:
            content = (BASE / report["job"] / (slug+".jsonl")).read_bytes()
            assert stage.h.digest(content) == report["suites"][slug]["sha"]
            assert content.endswith(b"\n") and content.count(b"\n") == n
            temp.write(content)
        temp.flush()
        merged = Path(temp.name)
        joined = sha(merged)
        x, token, config = encode(tag, merged)
    record = dict(job=os.environ["SLURM_JOB_ID"], tag=tag, pins=source_pins,
                  order=SUITES, systems=stage.MODELS, rows=n, cells=cells(x, n),
                  merged=joined, overlap=overlap(x, n), token=token, tokenizer=config,
                  versions=[transformers.__version__, tokenizers.__version__])
    validate(x, record)
    assert source_pins == pins(tag)
    folder = HOME / tag
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / "all.npz"
    assert not out.is_symlink()
    if out.exists():
        with np.load(out, allow_pickle=False) as f:
            assert set(f) == set(x) and all(np.array_equal(x[k], f[k]) for k in x)
    else:
        tmp = folder / "all.tmp.npz"
        np.savez(tmp, **x)
        tmp.replace(out)
    record["file"] = sha(out)
    atomic(dest / target(tag).name, record)
    print("PASS", tag, n, token["unique"], token["tokens"], token["truncated"],
          record["cells"], record["overlap"], record["versions"], flush=True)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Exception as exc:
        raise SystemExit("Bag encoding failed: " + type(exc).__name__) from None
