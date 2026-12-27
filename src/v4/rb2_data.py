"""Intact RewardBench 2 lists with native and intersection context eligibility."""

import argparse
from collections import Counter
import numpy as np
from tiebench import hx, model_path, sha256_file, load_json, save_json
from . import ROOT, REPORT, RUN, ARCHIVE, tulu_data as h, orientation_bank as study

PRE = "a076ac002784725f5334966de7a731137f143a17dcfc36cad6bb63d387290261"
RAW = ARCHIVE / ".bench/ac1244/reward2.parquet"
RELEASE = "c8ec60efbd75d2f9dcba4121e6101f7a6015abc38a34e034ae2c7ae886265958"
PUBLIC = REPORT / "rb2"
LOCK = PUBLIC / "enrollment.json"
ROOTS = RUN / "rb2"
LIMITS = {"tulu": 4096, "o37": 8192, "qwen3": 8192}
SECTIONS = ("Factuality", "Focus", "Math", "Precise IF", "Safety", "Ties")
SIZES = (475, 495, 183, 160, 450, 102)
TIES = 5


def design():
    assert sha256_file(ROOT / "prereg/v4_rb2.md") == PRE and sha256_file(RAW) == RELEASE
    return dict(
        protocol=PRE,
        source=RELEASE,
        build=sha256_file(__file__),
        limit=LIMITS,
        tulu=h.spec(),
        models={r: study.config(r) for r in study.MODELS},
    )


def read():
    import pyarrow.parquet as pq

    exposed = {
        h.normalize(h.hs.pair(r)[0])
        for r in h.hs.lines(h.get(h.STORAGE, h.heads.models()["help"]["pairs"]))
    }
    assert len(exposed) == load_json(study.PUBLIC / "enrollment.json")["counts"]["exposed_norm"]
    rows = pq.ParquetFile(RAW).read(use_threads=False).to_pylist()
    assert len(rows) == sum(SIZES)
    docs = []
    ids = {}
    idx = []
    groups = {}
    names = []
    for row in rows:
        q = row["prompt"]
        n = row["num_correct"]
        values = row["chosen"] + row["rejected"]
        assert (
            n == len(row["chosen"])
            and row["num_incorrect"] == len(row["rejected"])
            and 0 < n < len(values)
        )
        assert (
            row["total_completions"] == len(values)
            and q
            and all(isinstance(v, str) and v for v in values)
        )
        section = SECTIONS.index(row["subset"])
        tid = -1
        ref = 0
        if section < TIES:
            assert len(values) == 4 and n == 1
        else:
            kind, part = row["id"].split(":")
            assert kind in ("ref", "tied") and (kind == "ref") == (n == 1)
            ref = int(kind == "ref")
            tid = int(part)
        norm = h.normalize(q)
        names.append([section, n, tid, ref, groups.setdefault(norm, len(groups)), int(norm in exposed)])
        item = []
        for a in values:
            if (q, a) not in ids:
                ids[q, a] = len(docs)
                docs.append((q, a))
            item.append(ids[q, a])
        idx.append(item)
    section, right, unit, ref, group, exposed = np.array(names, np.int32).T
    index = np.full((len(rows), max(map(len, idx))), -1, np.int32)
    for j, v in enumerate(idx):
        index[j, : len(v)] = v
    assert np.array_equal(np.bincount(section), SIZES)
    assert np.array_equal(np.sort(unit[ref == 1]), np.sort(unit[(section == TIES) & (ref == 0)]))
    assert len(set(unit[ref == 1])) == 51
    return docs, dict(
        section=section, right=right, unit=unit, ref=ref, group=group, exposed=exposed, index=index
    )


def encode(reader, docs):
    if reader == "tulu":
        sp = h.tokenizer()
        for q, a in docs:
            lead = f"<|user|>\n{q}\n<|assistant|>\n"
            p = sp.encode(lead)
            x = sp.encode(lead + a)
            if not p or len(x) <= len(p) or x[: len(p)] != p:
                yield [], 0
            else:
                yield [sp.bos_id(), *x, sp.eos_id()], len(p) + 1
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path(reader), use_fast=True, local_files_only=True)
    assert tok.eos_token and tok.eos_token_id is not None
    settings = {"enable_thinking": False} if reader == "qwen3" else {}

    def ids(text):
        return tok(text, add_special_tokens=False, padding=False, truncation=False)["input_ids"]

    for j in range(0, len(docs), 256):
        block = docs[j : j + 256]
        p = ids(
            [
                tok.apply_chat_template(
                    [dict(role="user", content=q)],
                    add_generation_prompt=True,
                    tokenize=False,
                    **settings,
                )
                for q, _ in block
            ]
        )
        c = ids([a + tok.eos_token for _, a in block])
        for a, b in zip(p, c, strict=True):
            assert a and b and b[-1] == tok.eos_token_id
            yield a + b, len(a)


def complete(unit, eligible):
    mask = eligible.copy().astype(bool)
    bad = set(unit[~mask]) - {-1}
    return mask & ~np.isin(unit, list(bad))


def panel_names(a):
    foreign = a["exposed"] == 0
    return dict(
        native=a["native"], common=a["common"], clean=complete(a["unit"], a["common"] & foreign)
    )


def pack(reader, docs, rows):
    den = Counter()
    lookup = {}
    sequences = []
    starts = []
    lengths = []
    local = []
    for seq, p in encode(reader, docs):
        n = len(seq)
        lengths.append(n)
        if not p or n <= p + 1 or n > LIMITS[reader]:
            local.append(-1)
            den["length" if n > LIMITS[reader] else "boundary"] += 1
            continue
        key = (p, tuple(seq))
        if key not in lookup:
            lookup[key] = len(sequences)
            sequences.append(np.asarray(seq, np.int32))
            starts.append(p)
        else:
            den["token_duplicate"] += 1
        local.append(lookup[key])
    assert len(docs) == len(local)
    mapped = np.array(local + [-1], np.int32)[rows["index"]]
    present = rows["index"] >= 0
    full = ((mapped >= 0) | ~present).all(1)
    native = complete(rows["unit"], full)
    kept = np.unique(mapped[native][mapped[native] >= 0])
    remap = np.full(len(sequences) + 1, -1, np.int32)
    remap[kept] = np.arange(len(kept))
    index = remap[mapped]
    index[~native] = -1
    assert ((index >= 0) == (present & native[:, None])).all()
    size = np.array([len(sequences[i]) for i in kept])
    stats = dict(
        documents=len(docs),
        distinct_scored=len(kept),
        failures=dict(den),
        max_input=int(max(lengths)),
        max_kept=int(max(size)),
        tokens=int(size.sum()),
        raw_complete=int(full.sum()),
        dropped_twin=int((full & ~native).sum()),
        duplicate_lists=sum(len(set(map(int, v[v >= 0]))) < int(sum(v >= 0)) for v in index[native]),
    )
    return dict(
        rows,
        index=index,
        native=native,
        q=np.array(starts, np.int32)[kept],
        tokens=np.concatenate([sequences[i] for i in kept]),
        offset=np.r_[0, size.cumsum()],
    ), stats


def check_arrays(x):
    full = panel_names(x)
    assert np.all(full["clean"] <= full["common"]) and np.all(full["common"] <= full["native"])
    assert x["offset"][0] == 0 and x["offset"][-1] == len(x["tokens"])
    assert np.all(np.diff(x["offset"]) - x["q"] >= 2)
    assert set(x["index"].flat) == set(range(-1, len(x["q"])))
    for mask in full.values():
        assert np.array_equal(mask, complete(x["unit"], mask))
        a = x["index"][mask & (x["section"] < TIES)]
        assert np.all(a[:, :4] >= 0) and np.all(a[:, 4:] == -1)
        assert (x["index"][mask] >= 0).sum(1).min() >= 2
    return {k: np.bincount(x["section"][v], minlength=6).tolist() for k, v in full.items()}


def enroll():
    spec = design()
    docs, rows = read()
    print("unique documents", len(docs), flush=True)
    banks = {}
    rec = {}
    for r in LIMITS:
        banks[r], rec[r] = pack(r, docs, rows)
        print(r, rec[r], flush=True)
    common = np.logical_and.reduce([v["native"] for v in banks.values()])
    ROOTS.mkdir(parents=True, exist_ok=True)
    for r, x in banks.items():
        x["common"] = common
        rec[r]["n"] = check_arrays(x)
        path = ROOTS / (r + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                assert set(x) == set(z.files)
                for k, a in x.items():
                    np.testing.assert_array_equal(z[k], a)
        else:
            np.savez(path, **x)
        rec[r]["sha"] = sha256_file(path)
    report = dict(
        spec=spec,
        sections=list(SECTIONS),
        original=list(SIZES),
        families=rec,
        order=hx(docs),
        seen=np.bincount(rows["section"][rows["exposed"].astype(bool)], minlength=6).tolist(),
    )
    if LOCK.exists():
        assert load_json(LOCK) == report
    else:
        save_json(LOCK, report)
    print(rec)
    for r in LIMITS:
        load(r)


def load(r):
    path = ROOTS / (r + ".npz")
    proof = load_json(LOCK)
    assert design() == proof["spec"] and sha256_file(path) == proof["families"][r]["sha"]
    with np.load(path, allow_pickle=False) as z:
        x = dict(z)
    assert check_arrays(x) == proof["families"][r]["n"]
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if not p.parse_args().check:
        enroll()
    else:
        print({r: check_arrays(load(r)) for r in LIMITS})
