"""Grade-free encoding of all three RAGTruth QA arms, sharing identical tokens."""
from pathlib import Path
import json
import os
import sys
import tempfile

import numpy as np

from rank2 import direct_encode as lm, rbench_encode as rm, ground_enroll as cohort
from rank2.acquire import ROOT, sha
from rank2.encode import BASE, CAP, sig
from rank2.weights import verify


DIR = ROOT / "rank2/evidence"
HOME = BASE / "ground/tokens"
SUITES = list(cohort.SUITES)
WIDTH = len(cohort.MODELS)
REWARDS = ["l1", "q17", "q4", "tulu"]
DIRECT = sorted(lm.MODELS)
TAGS = REWARDS + DIRECT
SEED = 2026123191
TULU_PAD = 128256
GOAL = ("Is the candidate a relevant answer with every factual claim supported by the source passages? "
        "Reject contradictions, ungrounded statements, blank or truncated answers and unwarranted refusals. "
        'Accept an appropriate abstention such as "Unable to answer based on given passages." '
        "when the passages lack the information needed to answer. "
        "If no passages are displayed, estimate whether the candidate met these requirements from the "
        "question and candidate alone. The absence of passages from this view does not itself justify abstaining.")


def target(tag):
    return DIR / f"ground_enc_{tag}.json"


def private():
    path = Path(os.environ["RANK_PRIVATE"])
    assert path.resolve() == cohort.stage._directory(os.environ["SLURM_JOB_ID"]).resolve()
    return path


def pins(tag):
    assert tag in TAGS and WIDTH == 6 and SUITES == ["q", "e", "w"] and CAP == 8192
    paths = [ROOT / "prereg" / f"rank2_ground_{name}.md"
             for name in ("design", "enrollment", "scoring")]
    assert GOAL in paths[-1].read_text() and cohort.stage.ABSTENTION in GOAL
    paths.extend([cohort.stage.MANIFEST, cohort.MANIFEST, Path(cohort.stage.__file__),
                  Path(cohort.__file__), Path(__file__).resolve(), ROOT / "rank2/encode.py",
                  Path(rm.__file__), ROOT / "rank2/weights.py"])
    if tag in DIRECT:
        paths.extend([Path(lm.__file__), lm.manifest(tag), ROOT / "prereg/rank2_direct.md"])
    else:
        paths.extend([DIR / f"{tag}_lock.json", ROOT / "src/v4/style_data.py"])
    return {str(p.resolve().relative_to(ROOT)): sha(p) for p in paths}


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


def validate(x, z):
    token, n = z["token"], z["rows"]
    assert z["systems"] == cohort.MODELS
    assert set(x) == {"tokens", "offset", "ref", "raw"}
    assert all(a.dtype.kind in "iu" for a in x.values())
    assert token["sig"] == {k: sig(a) for k, a in x.items()}
    lengths = np.diff(x["offset"])
    assert x["tokens"].ndim == x["offset"].ndim == 1
    assert x["offset"][0] == 0 and x["offset"][-1] == len(x["tokens"]) == token["tokens"]
    assert (lengths > 0).all() and lengths.max() <= CAP and x["tokens"].min() >= 0
    assert token["unique"] == len(lengths)
    assert np.array_equal(np.unique(x["ref"]), np.arange(len(lengths)))
    assert x["raw"].shape == x["ref"].shape == (len(SUITES)*n, WIDTH)
    assert token["rows"] == len(x["ref"]) and token["slots"] == x["ref"].size
    assert np.array_equal(lengths[x["ref"]], np.minimum(x["raw"], CAP))
    assert token["truncated"] == int((x["raw"] > CAP).sum())
    assert token["affected"] == int((x["raw"] > CAP).any(axis=1).sum())
    assert z["cells"] == cells(x, n)
    if z["tag"] in REWARDS:
        pad = z["tokenizer"]["pad"]
        assert pad == token["pad"] and (x["tokens"][x["offset"][1:] - 1] != pad).all()
        if z["tag"] == "tulu":
            assert pad == TULU_PAD
    else:
        assert z["tag"] in DIRECT and len(z["tokenizer"]["labels"]) == 2


def read(tag):
    """Recheck a promoted encoding and its private arrays, without re-tokenizing."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    z = json.loads(target(tag).read_bytes())
    assert z["tag"] == tag and z["order"] == SUITES and z["pins"] == pins(tag)
    p = HOME / tag / "all.npz"
    assert not p.is_symlink() and sha(p) == z["file"]
    with np.load(p, allow_pickle=False) as f:
        x = dict(f)
    validate(x, z)
    return x, z


def encode(tag, merged):
    if tag in DIRECT:
        tok, config = lm.tokenizer(tag)
        model = json.loads(lm.manifest(tag).read_bytes())
        assert config == model["tokenizer"] and model["tag"] == tag
        assert model["code"] == sha(Path(lm.__file__)) and model["plan"] == sha(lm.PLAN)
        assert model["model"]["repo"] == lm.MODELS[tag][0]
        home = lm.verify(tag, model)
        # The shared verdict tokenizer iterates path.open() directly. Own the
        # temporary stream here so it closes before the merged file is removed.
        class Bank:
            def open(self):
                with merged.open(encoding="utf-8") as stream:
                    yield from stream
        x, token = lm.tokenize(tag, tok, Bank(), GOAL)
    else:
        from transformers import AutoTokenizer
        assert tag in REWARDS
        home = verify(tag, False)
        tok = AutoTokenizer.from_pretrained(home, local_files_only=True, trust_remote_code=False)
        x, token = rm.build(tok, merged, WIDTH)
        config = dict(pad=token["pad"])
    cfg = json.loads((home / "config.json").read_bytes())
    assert cfg["max_position_embeddings"] >= CAP and x["tokens"].max() < cfg["vocab_size"]
    assert 0 <= config["pad"] < cfg["vocab_size"]
    if tag == "tulu":
        assert cfg.get("pad_token_id") is None and config["pad"] == TULU_PAD < cfg["vocab_size"]
    elif tag in REWARDS:
        assert cfg["pad_token_id"] == config["pad"]
    return x, token, config


def main(tag):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.umask(0o077)
    os.environ["RAYON_NUM_THREADS"] = os.environ.get("SLURM_CPUS_PER_TASK", "2")
    import transformers
    import tokenizers
    source_pins = pins(tag)
    report, _ = cohort.enrollment()
    n = report["suites"]["q"]["rows"]
    dest = private()
    with tempfile.NamedTemporaryFile(dir=dest, suffix=".jsonl") as temp:
        for slug in SUITES:
            info = report["suites"][slug]
            assert (info["rows"], info["slots"]) == (n, n*WIDTH)
            assert info["systems"] == cohort.MODELS
            content = (BASE / report["job"] / (slug + ".jsonl")).read_bytes()
            assert cohort.nq.digest(content) == info["sha"]
            assert content.endswith(b"\n") and content.count(b"\n") == n
            temp.write(content)
        temp.flush()
        merged = Path(temp.name)
        joined = sha(merged)
        x, token, config = encode(tag, merged)
    record = dict(job=os.environ["SLURM_JOB_ID"], tag=tag, pins=source_pins,
                  order=SUITES, systems=cohort.MODELS, rows=n, cells=cells(x, n),
                  merged=joined, token=token,
                  tokenizer=config, versions=[transformers.__version__, tokenizers.__version__])
    validate(x, record)
    assert source_pins == pins(tag)
    folder = HOME / tag
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / "all.npz"
    if out.exists():
        with np.load(out, allow_pickle=False) as f:
            assert set(f) == set(x) and all(np.array_equal(x[k], f[k]) for k in x)
    else:
        tmp = folder / "all.tmp.npz"
        np.savez(tmp, **x)
        tmp.replace(out)
    record["file"] = sha(out)
    rm.atomic(dest / target(tag).name, record)
    print("PASS", tag, n, token["unique"], token["tokens"], token["truncated"], flush=True)


if __name__ == "__main__":
    try:
        cohort.stage._private_call(lambda: main(*sys.argv[1:]))
    except cohort.stage.StageError as error:
        raise SystemExit(f"RAGTruth QA encoding failed: {error}") from None
