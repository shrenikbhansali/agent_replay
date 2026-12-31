"""Stage grade-free B and U from the exact HELM closed Q and E banks.

Run python -m rank2.bag_stage, then promote only bag_stage.json.
Run python -m rank2.bag_stage verify to regenerate both shuffles from scratch.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np

from rank2 import bag_words as words, helm_controls as controls
from rank2 import helm_enroll as e, helm_stage as h

ROOT, BASE, DIR = h.ROOT, e.BASE, e.EVID
MANIFEST = DIR / "bag_stage.json"
PLAN = ROOT / "prereg/rank2_bag.md"
MODELS = h.MODELS
SUITES = ["b", "u"]
ROWS, WIDTH = 1000, 31


def private():
    job = os.environ["SLURM_JOB_ID"]
    path = Path(os.environ["RANK_PRIVATE"])
    assert job.isdigit() and path.resolve() == (BASE/job).resolve()
    assert path.is_dir() and not path.is_symlink() and not (path.stat().st_mode & 0o077)
    return path


def pins():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert (words.SEED, words.ATTEMPTS) == (2026123197, 64)
    files = [Path(__file__).resolve(), Path(words.__file__), Path(controls.__file__),
             Path(e.__file__), Path(h.__file__), e.MANIFEST, h.MANIFEST,
             e.PLAN, e.PROTOCOL, ROOT/"prereg/rank2_helm_scoring.md", PLAN]
    return {str(f.resolve().relative_to(ROOT)): h.sha(f) for f in files}


def _load(report, key):
    f = BASE / report["job"] / (key+".jsonl")
    assert not f.is_symlink() and report["job"].isdigit()
    data = f.read_bytes()
    assert report["suites"][key] == dict(suite=key, systems=MODELS, rows=ROWS,
                                        slots=ROWS*WIDTH, sha=h.digest(data))
    assert data.endswith(b"\n") and data.count(b"\n") == ROWS
    return [json.loads(b) for b in data[:-1].split(b"\n")]


def _passage(q, prompt):
    # Slice known boundaries. A question or passage can itself contain either delimiter.
    text = prompt[len(h.INSTRUCTION+"\n\nPassage: "):-len("\n\nQuestion: "+q)]
    assert prompt == e.prompt(q, text)
    return text


def _source():
    src, ids = e.enrollment()
    assert len(MODELS) == WIDTH and len(ids["indices"]) == ROWS
    questions, passages, answers = [], [], []
    pairs = zip(_load(src, "cq"), _load(src, "ce"), strict=True)
    for i, ((closed, row), (opened, other)) in enumerate(pairs):
        q = closed[len(e.prompt("")):]
        p = _passage(q, opened)
        assert closed == e.prompt(q) and h.identifier(q) == ids["questions"][i]
        assert h.identifier(p) == ids["passages"][i]
        assert row == other and type(row) is list and len(row) == WIDTH
        assert all(type(a) is str for a in row)
        questions.append(q)
        passages.append(p)
        answers.append(row)
    source = dict(mapping=src["mapping"], cq=src["suites"]["cq"]["sha"],
                  ce=src["suites"]["ce"]["sha"])
    return source, ids, questions, passages, answers


def _checks(passages, transformed, answers, disruption):
    bits = {key: controls.flags(answers, texts).support
            for key, texts in {"e": passages, **transformed}.items()}
    assert np.array_equal(bits["b"], bits["e"])
    checks = {}
    for key, a in bits.items():
        assert a.shape == (ROWS, WIDTH)
        orig = bits["e"]
        checks[key] = dict(support=h.digest(a.tobytes()), supported=int(a.sum()),
                           lost=int((orig & ~a).sum()), gained=int((~orig & a).sum()),
                           rows_changed_support=int((orig != a).any(1).sum()))
        if key == "e":
            continue
        for p, new in zip(passages, transformed[key], strict=True):
            assert len(p) == len(new) and Counter(p.split()) == Counter(new.split())
            assert Counter(re.findall(r"\s+", p)) == Counter(re.findall(r"\s+", new))
        d = disruption[key]
        assert d["seed"] == words.SEED and d["attempts"] == words.ATTEMPTS
        assert d["protect"] is (key == "b") and d["rows"] == ROWS and d["slots"] == a.size
        assert d["supported_before"] == int(orig.sum()) and d["supported_after"] == int(a.sum())
        assert all(d[k] == checks[key][k] for k in ("lost", "gained", "rows_changed_support"))
        assert d["changed"] == sum(x != y for x, y in zip(passages, transformed[key]))
    return checks, bits


def _read(path, replay):
    z = json.loads(Path(path).read_bytes())
    assert z["pins"] == pins() and z["job"].isdigit() and list(z["suites"]) == SUITES
    source, ids, questions, passages, answers = _source()
    assert source == z["source"] and z["mapping"] == source["mapping"]
    transformed = {}
    for key in SUITES:
        texts = []
        for q, a, (prompt, row) in zip(questions, answers, _load(z, key), strict=True):
            assert a == row
            texts.append(_passage(q, prompt))
        transformed[key] = texts
        if replay:
            expected, stats = words.batch(questions, passages, answers, protect=key == "b")
            assert texts == expected and z["disruption"][key] == stats
    checks, bits = _checks(passages, transformed, answers, z["disruption"])
    assert checks == z["checks"]
    return z, ids, bits


def enrollment(path=MANIFEST, *, replay=False):
    """Verify hashes, source alignment, word multisets and physical support matrices."""
    z, ids, _ = _read(path, replay)
    return z, ids


def support(path=MANIFEST):
    """Boolean arrays [rows, generators] keyed e, b, u in original HELM retained order."""
    return _read(path, False)[2]


def stage():
    os.umask(0o077)
    root, pinned = private(), pins()
    source, _, questions, passages, answers = _source()
    banks, disruption, suites = {}, {}, {}
    for key in SUITES:
        banks[key], disruption[key] = words.batch(questions, passages, answers, protect=key == "b")
        rows = zip(questions, banks[key], answers, strict=True)
        content = b"".join(json.dumps([e.prompt(q, p), a], ensure_ascii=False).encode()+b"\n"
                           for q, p, a in rows)
        h.write(root / (key+".jsonl"), content)
        suites[key] = dict(suite=key, systems=MODELS, rows=ROWS, slots=ROWS*WIDTH, sha=h.digest(content))
        print("shuffled", key, json.dumps(disruption[key], allow_nan=False), flush=True)
    checks, _ = _checks(passages, banks, answers, disruption)
    z = dict(job=os.environ["SLURM_JOB_ID"], pins=pinned, mapping=source["mapping"], source=source,
             suites=suites, disruption=disruption, checks=checks, unicode=unicodedata.unidata_version)
    path = root / MANIFEST.name
    assert pins() == pinned and not path.exists()
    h.write(path, (json.dumps(z, indent=2, allow_nan=False)+"\n").encode())
    assert enrollment(path)[0] == z
    return z


def main(*args):
    if args == ("verify",):
        private()
        z, _ = enrollment(replay=True)
    elif not args:
        z = stage()
    else:
        raise SystemExit("Usage: python -m rank2.bag_stage [verify]")
    print("PASS", z["job"], json.dumps(z["checks"]), flush=True)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Exception as exc:
        raise SystemExit("Bag stage failed: " + type(exc).__name__) from None
