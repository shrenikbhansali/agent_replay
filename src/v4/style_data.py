"""Enrollment for complete-grid RM-Bench and all five PPE tasks."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import numpy as np

from tiebench import sha256_file, load_json, save_json
from . import ROOT, NEW, REPORT, RUN, reward_models as rm

sys.path.insert(0, str(ROOT / "demo" / "matching"))
import ppe  # noqa: E402

PLAN = "bc624965e540c24f8ce311f4437471258c6c4179ac045647b81b127ea4730f00"
PIN = "5fb85c04d5ce28700cf9d84a2f414db8950e163af8759d72a394f02f9f394328"
RMB = "ea371d3c54ff7c912c619cde580296fbc764f8f1e49e8f4853320ec698e40e81"
URL = ("https://raw.githubusercontent.com/THU-KEG/RM-Bench/"
       "73c52d7b27b361621361ec959ac6c0eb9bb7a689/data/total_dataset.json")
CACHE = NEW / "rmbench"
PPE = NEW / "ppe"
PUBLIC = REPORT / "matching" / "external"
STAGE = RUN / "styles"
SUBJECTS = ("sl", "sq", "sn")
DOMAINS = ("chat", "math", "code", "safety")
TASKS = ("rmb", *ppe.TASKS)
CAP = 16384


def spec(name):
    path = ROOT / "prereg/v4_style_models.json"
    assert sha256_file(path) == PIN
    assert sha256_file(ROOT / "prereg/v4_style_matching.md") == PLAN
    table = load_json(path)
    assert set(table) == set(SUBJECTS)
    return table[name]


def get(path, url, ref, fetch):
    if fetch and not path.exists():
        tmp = path.with_suffix(path.suffix + ".partial")
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        subprocess.run(
            ["curl", "-q", "-fsSL", "--proto", "=https", "--retry", "3", "--max-time", "150",
             url, "--output", str(tmp)], check=True,
        )
        assert sha256_file(tmp) == ref
        tmp.replace(path)
    assert sha256_file(path) == ref


def ready(name, fetch=False):
    folder = CACHE / "models" / name
    d = spec(name)
    index = rm.index(d)
    root = "https://huggingface.co/" + d["model"] + "/resolve/" + d["revision"] + "/"
    for file in ("config.json", index, *d["tokenizer"]):
        assert Path(file).name == file and not file.endswith(".py")
        rec = (d["tokenizer"] if file in d["tokenizer"] else d["files"])[file]
        get(folder / file, root + file, rec["sha256"], fetch)
        rm.check(folder / file, rec)
    positions = load_json(folder / index)["weight_map"]
    rm.validate_shards(d, positions)
    assert "score.weight" in positions
    return folder, positions


def rmb():
    path = CACHE / "total_dataset.json"
    assert sha256_file(path) == RMB
    a = json.loads(path.read_bytes())
    assert len(a) == len({str(r["id"]) for r in a}) == 1327
    assert len({r["prompt"] for r in a}) == 1325
    assert Counter(r["domain"] for r in a) == {
        "chat": 129, "math": 529, "code": 228, "safety-refuse": 284, "safety-response": 157}
    assert all(len(r["chosen"]) == len(r["rejected"]) == 3 for r in a)
    return a


def ppe_raw(archive, task):
    x, m = ppe.load(PPE, task)
    reader = f"data/{task}_best_of_k/{ppe.FIRST}.json"
    buf = archive.read(reader)
    assert sha256(buf).hexdigest() == m["files"][ppe.FIRST]["digest"]
    rows = ppe.loads(buf)
    y, pair, _, raw, _ = ppe.standardize(rows, sorted(ppe.tag(r) for r in rows))
    assert np.array_equal(y, x["y"]) and np.array_equal(pair, x["original"])
    assert np.array_equal([[len(a) for a in ans] for _, ans in raw], x["length"])
    return raw


def records():
    assert sha256_file(PPE / "data.zip") == ppe.SOURCES["data.zip"][1]
    with zipfile.ZipFile(PPE / "data.zip") as a:
        source = [(r["prompt"], r["chosen"] + r["rejected"]) for r in rmb()]
        for task in TASKS:
            if task != "rmb":
                source = ppe_raw(a, task)
            n = 6 if task == "rmb" else 32
            assert all(type(q) is str and len(v) == n and all(type(s) is str for s in v)
                       for q, v in source)
            yield task, source


def unique():
    docs = {}
    index = {}
    for t, rows in records():
        index[t] = np.array(
            [[docs.setdefault((q, d), len(docs)) for d in candidates] for q, candidates in rows],
            dtype=np.int32,
        )
    # The scorer will see shuffled single conversations, without answer labels, styles or ranks.
    permutation = np.random.default_rng(148223).permutation(len(docs))
    inverse = np.argsort(permutation).astype(np.int32)
    pairs = list(docs)
    return [pairs[i] for i in permutation], {t: inverse[i] for t, i in index.items()}


def document(tok, q, a):
    turns = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    s = tok.apply_chat_template(turns, tokenize=False)
    if tok.bos_token is not None and s.startswith(tok.bos_token):
        s = s[len(tok.bos_token):]
    return s


def encode(tok, docs, step=192):
    for offset in range(0, len(docs), step):
        batch = [document(tok, *item) for item in docs[offset: offset + step]]
        ids = tok(batch, return_attention_mask=False, padding=False, truncation=False)["input_ids"]
        assert len(ids) == len(batch)
        # A direct, unpadded call to the published recipe, at regular intervals.
        assert tok(batch[0])["input_ids"] == ids[0]
        for x in ids:
            if tok.bos_token_id is not None:
                assert x[:2] != [tok.bos_token_id] * 2
            yield np.asarray(x, np.int32)


def pack(tok, docs, index, cap):
    sequences, hashes = [], {}
    loc, lens = [], []
    bad_final = 0
    for seq in encode(tok, docs):
        lens.append(len(seq))
        if not (0 < len(seq) <= cap):
            loc.append(-1)
            continue
        sig = sha256(seq.tobytes()).digest()
        if sig not in hashes:
            hashes[sig] = len(sequences)
            sequences.append(seq)
            bad_final += int(seq[-1] == tok.pad_token_id)
        else:
            assert np.array_equal(sequences[hashes[sig]], seq)
        loc.append(hashes[sig])
    assert len(loc) == len(docs) and bad_final == 0
    data = dict(tokens=np.concatenate(sequences),
                offset=np.r_[0, np.cumsum([len(s) for s in sequences], dtype=np.int64)])
    summary = {}
    for t, idx in index.items():
        a = np.asarray(loc, np.int32)[idx]
        data[t] = a
        summary[t] = dict(
            n=len(idx), columns=idx.shape[1], max_length=int(np.asarray(lens)[idx].max()),
            complete=int((a >= 0).all(1).sum()), missing=int((a < 0).sum()),
            raw_unique=int(len(np.unique(idx))), sequences=int(len(np.unique(a[a >= 0]))),
            repeated_rows=int((np.diff(np.sort(idx, axis=1), axis=1) == 0).any(1).sum()),
            token_repeated_rows=int((np.diff(np.sort(a, axis=1), axis=1) == 0).any(1).sum()),
        )
    return data, summary


def verify(x):
    assert set(x) == {"tokens", "offset", *TASKS}
    assert x["offset"][0] == 0 and x["offset"][-1] == len(x["tokens"])
    assert np.all(np.diff(x["offset"]) > 0)
    idx = np.concatenate([x[t].ravel() for t in TASKS])
    assert idx.min() >= -1 and np.array_equal(np.unique(idx[idx >= 0]), np.arange(len(x["offset"]) - 1))
    for t in TASKS:
        assert x[t].shape == ((1327, 6) if t == "rmb" else (507 if t == "mbpp_plus" else 512, 32))


def certificate(name):
    return dict(plan=PLAN, generation=sha256_file(__file__), policy=name, weights=PIN, raw=RMB,
                ppe_archive=ppe.SOURCES["data.zip"][1], parser=sha256_file(ppe.__file__))


def lock(name):
    return PUBLIC / f"data_{name}.json"


def load(name):
    meta = load_json(lock(name))
    assert meta["spec"] == certificate(name)
    p = STAGE / name / "data.npz"
    assert meta["proof"] == sha256_file(p)
    with np.load(p, allow_pickle=False) as x:
        data = dict(x)
    verify(data)
    return data, meta


def enrollment(name, fetch=False, cap=CAP, check=False):
    from transformers import AutoTokenizer

    folder, _ = ready(name, fetch)
    get(CACHE / "total_dataset.json", URL, RMB, fetch)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    docs, index = unique()
    x, summary = pack(tok, docs, index, cap)
    verify(x)
    for t, s in summary.items():
        print(name, t, s, flush=True)
    if check or lock(name).is_file():
        old, rec = load(name)
        assert rec["summary"] == summary and rec["cap"] == cap
        for k in x:
            assert np.array_equal(x[k], old[k])
        return
    d = STAGE / name
    d.mkdir(mode=0o700, exist_ok=True, parents=True)
    p = d / "data.npz"
    np.savez(d / "build.npz", **x)
    (d / "build.npz").replace(p)
    rec = dict(spec=certificate(name), summary=summary, cap=cap,
               raw=len(docs), unique=len(x["offset"]) - 1, tokens=len(x["tokens"]),
               proof=sha256_file(p))
    print(save_json(lock(name), rec))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=SUBJECTS)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--cap", default=CAP, type=int, choices=[CAP, 32768])
    enrollment(**vars(p.parse_args()))

