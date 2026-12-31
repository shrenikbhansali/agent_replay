"""Encode the three SQuAD banks using the registered HELM verdict unchanged."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from rank2 import direct_encode as lm, helm_encode as original, span_stage
from rank2.acquire import ROOT, sha
from rank2.encode import BASE, CAP, sig
from rank2.rbench_encode import atomic


DIR = ROOT / "rank2/evidence"
HOME = BASE / "span/tokens"
SYSTEMS = list(span_stage.SYSTEMS)
SUITES, WIDTH = ["q", "e", "b"], 10
DIRECT = TAGS = list(original.DIRECT)
GOAL = original.GOAL
SEED = 2026123212


def _stage():
    from rank2 import span_enroll
    return span_enroll


def target(tag):
    return DIR / f"span_enc_{tag}.json"


def pins(tag):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert tag in TAGS == ["ms24", "o332", "q314"] == sorted(lm.MODELS)
    assert GOAL == original.GOAL and CAP == 8192 and SEED == 2026123212
    assert SUITES == ["q", "e", "b"] and WIDTH == len(SYSTEMS) == 10
    stage = _stage()
    paths = [Path(__file__), stage.MANIFEST, Path(stage.__file__), Path(span_stage.__file__),
             Path(original.__file__), original.target(tag), Path(lm.__file__), lm.manifest(tag),
             lm.PLAN, ROOT/"rank2/encode.py", ROOT/"rank2/rbench_encode.py", ROOT/"rank2/acquire.py"]
    result = {}
    for part in (stage.pins(), original.pins(tag),
                 {str(p.resolve().relative_to(ROOT)): sha(p) for p in paths}):
        for name, digest in part.items():
            assert result.setdefault(name, digest) == digest
    return result


def rows(x, n):
    assert type(n) is int and n > 0 and x["ref"].shape == (len(SUITES)*n, WIDTH)
    return {slug: slice(j*n, (j+1)*n) for j, slug in enumerate(SUITES)}


def cells(x, n):
    result = {}
    for slug, part in rows(x, n).items():
        raw = x["raw"][part]
        result[slug] = dict(distinct=len(np.unique(x["ref"][part])),
                            clipped=int((raw > CAP).sum()),
                            affected=int((raw > CAP).any(axis=1).sum()),
                            raw_max=int(raw.max()))
    return result


def overlap(x, n):
    refs = {key: x["ref"][part] for key, part in rows(x, n).items()}
    ids = {key: np.unique(ref) for key, ref in refs.items()}
    pairs = {}
    for j, b in enumerate(SUITES):
        for a in SUITES[:j]:
            equal = refs[a] == refs[b]
            pairs[a+b] = dict(distinct_shared=len(np.intersect1d(ids[a], ids[b])),
                              equal_positions=int(equal.sum()), equal_rows=int(equal.all(1).sum()))
    shared = np.intersect1d(np.intersect1d(ids["q"], ids["e"]), ids["b"])
    return dict(pairs=pairs, all_three=len(shared))


def validate(x, z):
    n, token = z["rows"], z["token"]
    assert z["systems"] == SYSTEMS and z["order"] == SUITES
    assert z["goal"] == lm.hexsum(GOAL) and set(z["sources"]) == set(SUITES)
    assert set(x) == {"raw", "tokens", "ref", "offset"}
    assert all(v.dtype == np.dtype("<i8" if k == "offset" else "<i4") for k, v in x.items())
    assert token["sig"] == {k: sig(a) for k, a in x.items()}
    assert x["tokens"].ndim == x["offset"].ndim == 1
    assert x["offset"][0] == 0 and x["offset"][-1] == len(x["tokens"]) == token["tokens"]
    length = np.diff(x["offset"])
    assert 0 < len(length) == token["unique"] <= token["templates"] <= token["slots"]
    assert (length > 10).all() and token["max"] == length.max() <= CAP and x["tokens"].min() >= 0
    assert x["raw"].shape == x["ref"].shape == (n*len(SUITES), WIDTH)
    assert token["rows"] == len(x["ref"]) and token["slots"] == x["ref"].size
    assert np.array_equal(np.unique(x["ref"]), np.arange(len(length)))
    assert np.array_equal(length[x["ref"]], np.minimum(x["raw"], CAP))
    assert token["truncated"] == int((x["raw"] > CAP).sum())
    assert token["affected"] == int((x["raw"] > CAP).any(axis=1).sum())
    assert z["cells"] == cells(x, n) and z["overlap"] == overlap(x, n)
    distinct = sum(v["distinct"] for v in z["cells"].values())
    paired = sum(v["distinct_shared"] for v in z["overlap"]["pairs"].values())
    assert distinct - paired + z["overlap"]["all_three"] == len(length)


def _model(tag):
    ref = json.loads(original.target(tag).read_bytes())
    assert ref["tag"] == tag and ref["pins"] == original.pins(tag)
    model = json.loads(lm.manifest(tag).read_bytes())
    assert model["tag"] == tag and model["model"]["repo"] == lm.MODELS[tag][0]
    assert model["code"] == sha(Path(lm.__file__)) and model["plan"] == sha(lm.PLAN)
    assert ref["tokenizer"] == model["tokenizer"]
    return model


def read(tag):
    """Validate promoted provenance and arrays, without models or grade access."""
    source = pins(tag)
    z = json.loads(target(tag).read_bytes())
    assert z["tag"] == tag and z["pins"] == source
    assert _model(tag)["tokenizer"] == z["tokenizer"]
    enrolled = json.loads(_stage().MANIFEST.read_bytes())
    assert enrolled["rows"] == z["rows"] and list(enrolled["suites"]) == SUITES
    assert z["sources"] == {k: c["sha"] for k, c in enrolled["suites"].items()}
    p = HOME / tag / "all.npz"
    assert not p.is_symlink() and sha(p) == z["file"]
    with np.load(p, allow_pickle=False) as f:
        x = dict(f)
    validate(x, z)
    return x, z


def merge(report, file):
    """Require the same ten raw answers in the same positions in each treatment."""
    n, job = report["rows"], report["job"]
    assert type(n) is int and n > 0 and job.isdigit()
    assert set(report["suites"]) == set(SUITES)
    baseline, sources = [], {}
    for arm, key in enumerate(SUITES):
        path = BASE / job / (key + ".jsonl")
        assert not path.is_symlink()
        data = path.read_bytes()
        spec = report["suites"][key]
        sources[key] = hashlib.sha256(data).hexdigest()
        assert spec["sha"] == sources[key]
        assert spec.get("rows", n) == n and spec.get("slots", WIDTH*n) == WIDTH*n
        assert spec.get("systems", SYSTEMS) == SYSTEMS and spec.get("suite", key) == key
        assert data.endswith(b"\n") and data.count(b"\n") == n
        for i, b in enumerate(data[:-1].split(b"\n")):
            row = json.loads(b)
            assert isinstance(row, list) and len(row) == 2
            prompt, answers = row
            assert isinstance(prompt, str) and prompt.strip()
            assert isinstance(answers, list) and len(answers) == WIDTH
            assert all(isinstance(a, str) for a in answers)
            if arm == 0:
                baseline.append(answers)
            else:
                assert answers == baseline[i]
        file.write(data)
    file.flush()
    return sources


def encode(tag, merged):
    model = _model(tag)
    home = lm.verify(tag, model)
    tok, config = lm.tokenizer(tag)
    assert config == model["tokenizer"]
    class Bank:
        def open(self):
            with merged.open(encoding="utf-8") as stream:
                yield from stream
    x, token = lm.tokenize(tag, tok, Bank(), GOAL)
    cfg = json.loads((home/"config.json").read_bytes())
    assert cfg["max_position_embeddings"] >= CAP and x["tokens"].max() < cfg["vocab_size"]
    assert 0 <= config["pad"] < cfg["vocab_size"]
    return x, token, config


def _publish(tag, x):
    folder = HOME / tag
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / "all.npz"
    assert not folder.is_symlink() and not dest.is_symlink()
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=folder) as stream:
            np.savez(stream, **x)
            stream.flush()
            try:
                os.link(stream.name, dest)
            except FileExistsError:
                pass
    assert not dest.is_symlink()
    with np.load(dest, allow_pickle=False) as held:
        assert set(held) == set(x) and all(
            held[k].dtype == v.dtype and np.array_equal(held[k], v) for k, v in x.items())
    return sha(dest)


def main(tag):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.umask(0o077)
    os.environ["RAYON_NUM_THREADS"] = os.environ.get("SLURM_CPUS_PER_TASK", "2")
    import transformers
    import tokenizers
    source_pins = pins(tag)
    stage = _stage()
    report, _ = stage.enrollment()
    dest = stage.private()
    n = report["rows"]
    with tempfile.NamedTemporaryFile(dir=dest, suffix=".jsonl") as temp:
        sources = merge(report, temp)
        merged = Path(temp.name)
        joined = sha(merged)
        x, token, config = encode(tag, merged)
    record = dict(job=os.environ["SLURM_JOB_ID"], tag=tag, pins=source_pins,
                  order=SUITES, systems=SYSTEMS, rows=n, cells=cells(x, n),
                  merged=joined, sources=sources, goal=lm.hexsum(GOAL),
                  overlap=overlap(x, n), token=token, tokenizer=config,
                  versions=[transformers.__version__, tokenizers.__version__])
    validate(x, record)
    record["file"] = _publish(tag, x)
    assert source_pins == pins(tag)
    atomic(dest / target(tag).name, record)
    print("PASS", tag, n, token["unique"], token["tokens"], token["truncated"],
          record["cells"], record["overlap"], record["versions"], flush=True)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Exception as exc:
        raise SystemExit("Span encoding failed (" + type(exc).__name__ + ")") from None
