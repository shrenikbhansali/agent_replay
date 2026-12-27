"""Predict orientation changes using training ties and anonymous response text alone."""

import hashlib
import numpy as np
from tiebench import sha256_file, load_json, save_json, model_path, hx
from . import NEW, REPORT, ROOT
from . import hidden_preference as h
from . import uf_external_data as e
from . import uf_score as us

PROTOCOL = "ae945d7c35742976ff0f2716b1e6f92fbaa81c55ba37f85513df51ce6f353421"
LOCK = REPORT / "hidden/lexical_lock.json"
TMP = NEW / "hidden"
TASKS = ("ties", "strict", "arena", "alpaca")


def verify():
    assert sha256_file(ROOT / "prereg/v4_lexical.md") == PROTOCOL
    assert sha256_file(e.LOCK) == us.LOCKED
    assert sha256_file(h.SOURCE / "summary.json") == h.E15


def training():
    import orjson

    data = h.DATA / "train_tokenized.jsonl"
    m = load_json(h.SOURCE / "summary.json")["data_manifest"]
    by_side = (hashlib.sha256(), hashlib.sha256())
    docs = []
    with data.open("rb") as f:
        for i, line in enumerate(f):
            row = orjson.loads(line)
            tie = row["is_tie"]
            assert tie == (abs(row["score_c"] - row["score_r"]) < 1e-9)
            by_side[int(tie)].update((row["pair_key"] + "\n").encode())
            if tie:
                docs.extend([row["c_ids"], row["r_ids"]])
    assert i + 1 == m["n_train_total_kept"]
    assert by_side[0].hexdigest() == m["strict_pairs_digest"]
    assert by_side[1].hexdigest() == m["tie_unordered_multiset_digest"]
    assert len(docs) == 2 * m["n_train_distinct_ties"] == 2 * 7290
    return docs, sha256_file(data)


def document(ids, idf):
    j, c = np.unique(ids, return_counts=True)
    assert len(c)
    w = (1 + np.log(c)) * idf[j]
    return j, w / np.sqrt((w * w).sum())


def fit(docs, size):
    assert len(docs) > 0 and len(docs) % 2 == 0
    df = np.zeros(size, int)
    for y in docs:
        df[np.unique(y)] += 1
    idf = 1 + np.log((1.0 + len(docs)) / (1.0 + df))
    w = np.zeros(size)
    length = np.log(np.array(list(map(len, docs)), float)).reshape(-1, 2)
    for i, y in enumerate(docs):
        j, val = document(y, idf)
        w[j] += (-1 if i % 2 else 1) * val
    return idf, w / (len(docs) // 2), float((length[:, 0] - length[:, 1]).mean())


def score(docs, idf, w):
    def one(y):
        j, val = document(y, idf)
        return np.sum(w[j] * val)

    return np.array([one(y) for y in docs])


def layout(t):
    if t in h.PANELS:
        rows, items, _, _, key = h.load_pairs(t)
        docs = [dict(q=r["prompt"], a=z) for r, pair in zip(rows, items, strict=True) for z in pair]
        ix = np.arange(len(docs)).reshape(-1, 2)
    else:
        docs = e.load_frame(t, "docs")
        ix = np.array([z["which"] for z in e.load_frame(t, "pairs")], int)
        key = hx(load_json(e.LOCK)["panels"][t])
    return docs, ix, key


def predict(t, tok, idf, w):
    docs, ix, key = layout(t)
    forecast = []
    lengths = []
    cuts = []
    for start in range(0, len(docs), 512):
        pairs, clip = us.tokenize(tok, docs[start : start + 512])
        answers = [y for _, y in pairs]
        forecast.extend(score(answers, idf, w))
        lengths.extend(list(map(len, answers)))
        cuts.extend(clip)
    arrays = dict(scores=np.array(forecast)[ix], lengths=np.array(lengths)[ix], clip=np.array(cuts)[ix])
    side = direction(arrays)
    rec = dict(
        n=len(ix),
        n_docs=len(docs),
        left=int((side > 0).sum()),
        right=int((side < 0).sum()),
        abstain=int((side == 0).sum()),
        data=key,
        signature=signature(arrays),
    )
    return rec, arrays


def direction(arrays):
    a = arrays["scores"]
    return np.sign(a[:, 0] - a[:, 1])


def signature(arrays):
    return hx(
        {k: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for k, x in arrays.items()}
    )


def path(t):
    return TMP / (t + "_lexical.npz")


def read(t):
    verify()
    lock = load_json(LOCK)
    assert lock["source"] == sha256_file(__file__) and lock["plan"] == PROTOCOL
    assert lock["transfer"] == us.LOCKED and lock["history"] == h.E15
    panel = lock["panels"][t]
    arrays = dict(np.load(path(t), allow_pickle=False))
    assert panel["signature"] == signature(arrays)
    assert panel["data"] == layout(t)[2]
    return arrays, lock["log_length_delta"]


def freeze():
    from transformers import AutoTokenizer

    verify()
    tok = AutoTokenizer.from_pretrained(str(model_path("zs")), use_fast=True, local_files_only=True)
    docs, source = training()
    idf, w, delta = fit(docs, len(tok))
    lock = dict(
        history=h.E15,
        transfer=us.LOCKED,
        source=sha256_file(__file__),
        plan=PROTOCOL,
        train=source,
        pairs=len(docs) // 2,
        log_length_delta=delta,
        vocab_size=len(w),
        weight_norm=float(np.sqrt(np.sum(w * w))),
        signature=signature(dict(w=w, idf=idf)),
        panels={},
    )
    for t in TASKS:
        rec, arrays = predict(t, tok, idf, w)
        print(t, rec, flush=True)
        lock["panels"][t] = rec
        if LOCK.exists():
            assert rec == load_json(LOCK)["panels"][t]
        TMP.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path(t), **arrays)
    if LOCK.exists():
        assert load_json(LOCK) == lock
    else:
        print("frozen", save_json(LOCK, lock))


if __name__ == "__main__":
    freeze()
