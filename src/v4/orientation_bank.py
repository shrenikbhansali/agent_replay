"""Same-text HelpSteer training sets and anonymous answer banks across benchmarks."""

import argparse
from collections import defaultdict
import os
import time
from itertools import combinations

import numpy as np
from tiebench import hx, sha256_file, save_json, load_json, model_path
from . import ROOT, ARCHIVE, RUN, REPORT
from . import tulu_data as t, uf_bank as b, uf_score as us

PROTO = "607b82f6d570cfa9b27100a1ac5f63867b8f3327f71d7dd5f29e9088fce6e52a"
RB = ARCHIVE / ".bench/ac1244/reward.parquet"
FILTERED = "65473c20ed0627e02503557ae102c25c6b0e66b5ed69ee327e224bb95e70ca29"
MODELS = ("qwen3", "o37")
HOME = RUN / "orientation_trial"
PUBLIC = REPORT / "orientation_trial"
SEEDS = (146201, 146202, 146203)
ARMS = ("min", "higher", "coin", "short", "fliptie", "split", "weak60", "weak55")
TRAIN = ("inverted", "ties")
SLICES = ("valid", "valid_extremes", "hs2", "hs2_valid", "hs2_draw", "arena", "h4", "prm", "reward")


def config(r):
    assert sha256_file(ROOT / "prereg/v4_orientation_trial.md") == PROTO and r in MODELS
    assert sha256_file(RB) == FILTERED
    return dict(
        protocol=PROTO,
        prior=t.spec(),
        filtered=FILTERED,
        packer=sha256_file(__file__),
        enrollment=sha256_file(t.LOCK),
        base=b.configuration(r),
    )


def enroll():
    import pyarrow.parquet as pq

    pool = t.Pool()
    t.main_release(pool)
    t.other(pool)
    target = pq.read_table(RB, columns=["subset", "prompt", "chosen", "rejected"])
    assert len(target) == 2985
    labels = []
    for row in target.to_pylist():
        n = len(pool.comps)
        pool.pair("reward", row["prompt"], row["chosen"], row["rejected"], True)
        if n < len(pool.comps):
            labels.append(row["subset"])
    kept = defaultdict(list)
    ids = defaultdict(set)
    for tag, i, j in pool.comps:
        assert pool.queries[i] == pool.queries[j]
        if tag not in (*TRAIN, "dominated", *SLICES):
            continue
        kept[tag].append((i, j))
        ids[tag].add(pool.queries[i])
        if tag in SLICES:
            assert pool.queries[i] not in pool.exposed
    assert [len(kept[k]) for k in (*TRAIN, "dominated")] == [7168, 955, 1478]
    assert len(kept["arena"]) <= 3957
    front = kept["inverted"] + kept["ties"]
    assert len({pool.docs[i][0] for i, j in front}) == 8123
    assert len({v for pair in front for v in pair}) == 2 * 8123
    assert set(kept["dominated"]) <= set(kept["inverted"])
    lookup = {}
    qid = {}
    order = []
    groups = []

    def point(i):
        if i not in lookup:
            lookup[i] = len(lookup)
            order.append(pool.docs[i])
            groups.append(qid.setdefault(pool.queries[i], len(qid)))
        return lookup[i]

    def panel(rows):
        return np.array([[point(i), point(j)] for i, j in rows], np.int64)

    arrays = {"visit": panel(front)}
    for k in (*TRAIN, "dominated", *SLICES):
        arrays[k] = panel(kept[k])
    classnames = sorted(set(labels))
    arrays["reward_classes"] = np.array([classnames.index(k) for k in labels], np.int32)
    arrays["group"] = np.asarray(groups, np.int32)
    overlaps = {k + "_" + u: len(ids[k] & ids[u]) for k, u in combinations((*TRAIN, *SLICES), 2)}
    report = dict(
        order=hx(order),
        exact_training=len(front),
        exposed_norm=len(pool.exposed),
        dataset_counts=dict(pool.count),
        used={k: len(v) for k, v in kept.items()},
        subsets=classnames,
        overlaps=overlaps,
        prompts={k: len(v) for k, v in ids.items()},
    )
    return order, arrays, report


def describe(a):
    L = np.diff(a["offset"])
    q = a["q"]
    assert a["offset"][0] == 0 and a["offset"][-1] == len(a["tokens"])
    assert a["group"].shape == L.shape == q.shape == a["clip"].shape
    assert np.all((L > q) & (L <= 1024) & (q > 0) & (q <= 512)) and np.min(a["tokens"]) >= 0
    assert np.array_equal(np.vstack([a["inverted"], a["ties"]]), a["visit"])
    assert np.array_equal(a["visit"].ravel(), np.arange(8123 * 2))
    assert len(a["reward_classes"]) == len(a["reward"])
    caps = L - q

    def same(i, j):
        start = a["offset"]
        return np.array_equal(
            a["tokens"][start[i] : start[i + 1]], a["tokens"][start[j] : start[j + 1]]
        )

    result = {}
    for k in (*TRAIN, "dominated", *SLICES):
        idx = a[k]
        i, j = idx.T
        assert idx.min() >= 0 and idx.max() < len(L) and np.all(i != j)
        assert np.all(a["group"][i] == a["group"][j])
        assert np.all(q[i] == q[j])
        if k in SLICES:
            assert idx.min() >= 8123 * 2
        sameids = [(m, n) for m, n in idx if L[m] == L[n] and same(m, n)]
        result[k] = dict(
            n=len(idx),
            prompts=len(set(a["group"][i].tolist())),
            clipped=int(a["clip"][idx].any(1).sum()),
            token_identical=len(sameids),
            equal_size=int(np.sum(caps[i] == caps[j])),
            near=int(np.sum(10 * np.abs(caps[i] - caps[j]) <= np.maximum(caps[i], caps[j]))),
            difference=float(np.mean(caps[i] - caps[j])),
        )
    return result


def prepare(r):
    from transformers import AutoTokenizer

    tic = time.monotonic()
    home = HOME / r / "data"
    home.mkdir(parents=True, exist_ok=True)
    if (home / "complete.json").exists():
        read(r)
        return
    cfg = config(r)
    docs, a, counts = enroll()
    print("enrolled", len(docs), counts["used"], flush=True)
    tok = AutoTokenizer.from_pretrained(model_path(r), local_files_only=True, use_fast=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert pad is not None
    flat, q, clip, offset = [], [], [], [0]
    for i in range(0, len(docs), 384):
        pairs, cuts = us.tokenize(tok, [dict(q=x, a=y) for x, y in docs[i : i + 384]], r)
        b.add_batch(flat, q, clip, offset, pairs, cuts)
    a.update(
        tokens=np.concatenate(flat),
        q=np.array(q, np.int32),
        clip=np.array(clip, bool),
        offset=np.array(offset, np.int64),
    )
    summary = describe(a)
    np.savez(home / "pack.npz", **a)
    meta = dict(
        config=cfg,
        pad=int(pad),
        counts=counts,
        summary=summary,
        total_tokens=len(a["tokens"]),
        digest={k: b.sha_array(x) for k, x in a.items()},
        source=sha256_file(home / "pack.npz"),
        job=os.environ["SLURM_JOB_ID"],
        seconds=time.monotonic() - tic,
    )
    print("saved", save_json(home / "complete.json", meta), flush=True)
    read(r)
    print("checked", summary, flush=True)


def read(r):
    home = HOME / r / "data"
    meta = load_json(home / "complete.json")
    assert config(r) == meta["config"] and sha256_file(home / "pack.npz") == meta["source"]
    with np.load(home / "pack.npz", allow_pickle=False) as f:
        a = dict(f)
    assert meta["digest"] == {k: b.sha_array(x) for k, x in a.items()}
    assert meta["summary"] == describe(a)
    return a, meta, sha256_file(home / "complete.json")


def certify():
    reports = {}
    for r in MODELS:
        a, meta, h = read(r)
        reports[r] = dict(
            receipt=h,
            summary=meta["summary"],
            source=meta["source"],
            tokens=meta["total_tokens"],
            order={
                k: meta["digest"][k]
                for k in (*TRAIN, "visit", "dominated", *SLICES, "group", "reward_classes")
            },
        )
        if len(reports) == 1:
            counts = meta["counts"]
        assert counts == meta["counts"] and reports[r]["order"] == reports[MODELS[0]]["order"]
    doc = dict(reports=reports, counts=counts, plan=PROTO)
    dest = PUBLIC / "enrollment.json"
    if dest.exists():
        assert load_json(dest) == doc
    else:
        save_json(dest, doc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=(*MODELS, "certify"))
    arg = ap.parse_args().model
    if arg == "certify":
        certify()
    else:
        prepare(arg)
