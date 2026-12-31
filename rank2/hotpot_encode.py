"""Paired crossed verification on HotpotQA. No reference columns or human labels."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
from rank2 import hotpot_generate as gen,hotpot_inputs as inp,hotpot_enroll as enroll
from rank2 import direct_encode as lm, helm_encode as original
from rank2.acquire import ROOT, sha
from rank2.encode import BASE,CAP,sig
from rank2.rbench_encode import atomic

DIR=ROOT/"rank2/evidence"
HOME=BASE/"hotpot/verdict"
SYSTEMS=list(inp.m.GEN)
SUITES=["cq","cr","ce","oq","or","oe"]
TAGS=sorted(lm.MODELS)
WIDTH=8
SEED=2026123242
GOAL=original.GOAL
PLAN=ROOT/"prereg/rank2_hotpot_scoring.md"


def target(tag):
    return DIR/f"hotpot_enc_{tag}.json"


def pins(tag):
    assert __debug__ and tag in TAGS and len(SYSTEMS)==WIDTH and CAP==8192
    assert GOAL in PLAN.read_text()
    paths=[PLAN,Path(__file__),Path(lm.__file__),Path(gen.__file__),Path(inp.__file__),
           Path(inp.m.__file__),Path(enroll.__file__),enroll.MANIFEST,Path(original.__file__),
           lm.manifest(tag),original.target(tag),inp.m.path(tag)]
    for k in SYSTEMS:
        paths.extend([gen.report(k),inp.path(k),inp.m.path(k)])
    return {str(p.resolve().relative_to(ROOT)):sha(p) for p in paths}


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
    union = np.unique(np.concatenate(list(ids.values())))
    return dict(pairs=pairs,union=len(union))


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
    assert z["overlap"]["union"]==len(length)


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
    enrolled=json.loads(enroll.MANIFEST.read_bytes())
    assert enrolled["eligible"]==z["rows"]
    p=HOME/tag/"all.npz"
    assert not p.is_symlink() and sha(p)==z["file"]
    with np.load(p,allow_pickle=False) as data:
        x=dict(data)
    validate(x,z)
    return x,z


def assemble(u):
    n=len(u["questions"])
    data={}
    for k in SYSTEMS:
        inp.m.verify(k)
        bank,r=gen.read(k)
        assert r["plan"]["input"]==sha(inp.path(k))
        assert set(bank)==set("qr") and all(len(v)==n for v in bank.values())
        par=r["parity"]
        assert par["n"]==24 and par["first"]>=21 and par["text"]>=15
        data[k]=bank
    return {g:[list(row) for row in zip(*(data[k][knd] for k in SYSTEMS),strict=True)]
            for g,knd in [("c","q"),("o","r")]}


def merge(u,file):
    banks=assemble(u)
    sources={}
    for key in SUITES:
        g,k=key
        digest=hashlib.sha256()
        for i,q in enumerate(u["questions"]):
            prompt=enroll.h.prompt(q,None if k=="q" else u[k][i])
            row=banks[g][i]
            assert len(row)==WIDTH and all(type(t) is str for t in row)
            b=(json.dumps([prompt,row],ensure_ascii=False)+"\n").encode()
            file.write(b)
            digest.update(b)
        sources[key]=digest.hexdigest()
    file.flush()
    return sources


def encode(tag, merged):
    model = _model(tag)
    home = lm.verify(tag, model)
    tok, config = lm.tokenizer(tag)
    assert config == model["tokenizer"]
    assert config["template"]==inp.m.verify(tag)["meta"]["fixed_template"]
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
    report,u=enroll.read()
    dest=enroll.s.prev.private()
    n=report["eligible"]
    with tempfile.NamedTemporaryFile(dir=dest, suffix=".jsonl") as temp:
        sources = merge(u, temp)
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
    main(*sys.argv[1:])
