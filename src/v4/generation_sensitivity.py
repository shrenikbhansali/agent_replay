"""Matched excerpts and sensitivity to the generation cap in the archived IFEval study."""

from itertools import product, combinations
import random
import hashlib
import numpy as np
from tiebench import sha256_file, load_json, save_json, model_path, hx
from . import ROOT, REPORT
from . import hidden_generation as gen
from . import hidden_preference as h
from . import ifeval_data as it
from . import uf_lexical as lex
from . import uf_external_data as e

BASE = "f9cd6f1012a72127ca2fdec80a5cf84a1cd66173d98909982de4f70d53c62ce5"
PRE = "29b37157a0c59c2e7ddc56464cea865acab26f90022068952905344defe8c33d"
WIDTHS = (8, 16, 32, 64, 128, 256)


def length_profile(x):
    a, b = np.asarray(x).T
    delta = np.log(a) - np.log(b)
    return dict(
        n=len(a),
        left=float(np.mean(a)),
        right=float(np.mean(b)),
        raw=float(np.mean(a - b)),
        log_length=float(delta.mean()),
        ratio=float(np.exp(delta.mean())),
        shorter=float(gen.metric(b, a).mean()),
        median_change=float(np.median(a - b)),
    )


def consumed(identity):
    import orjson

    items = []
    path = h.DATA / "train_tokenized.jsonl"
    assert sha256_file(path) == load_json(lex.LOCK)["train"]
    with path.open("rb") as f:
        for row in f:
            z = orjson.loads(row)
            items.append((z["pair_key"], len(z["c_ids"]), len(z["r_ids"])) if z["is_tie"] else None)
    full = [v[1:] for v in items if v is not None]
    out = dict(all=length_profile(full))
    for s in h.SEEDS:
        order = list(range(len(items)))
        random.Random(s).shuffle(order)
        order = order[: (len(order) // 32) * 32]
        assert len(order) == 61024
        key = ",".join(map(str, order)) + ":" + str(len(order))
        cert = identity[str(s)]
        assert hashlib.sha256(key.encode()).hexdigest() == cert["pair_order_digest"]
        used = [items[k] for k in order if items[k] is not None]
        raw = "".join(v[0] + "\n" for v in used)
        assert hashlib.sha256(raw.encode()).hexdigest() == cert["consumed_tie_unordered_digest"]
        assert len(used) == cert["n_ties_consumed"]
        out[str(s)] = length_profile([r[1:] for r in used])
    return out


def excerpt(a, b, width=None, after=False):
    start = gen.prefix(a, b) if after else 0
    end = min(len(a), len(b))
    if width is not None:
        end = min(end, start + width)
    return a[start:end], b[start:end]


def repeated(z, n):
    """Fraction of n-grams that have occurred at least once earlier in the excerpt."""
    size = len(z) - n + 1
    if size <= 0:
        return 0.0
    items = {tuple(z[i : i + n]) for i in range(size)}
    return 100 * (size - len(items)) / size


def score_pair(a, b, idf, w):
    assert len(a) == len(b)
    if not a or a == b:
        return 50.0
    p, q = lex.score([a, b], idf, w)
    return float(gen.metric(p, q))


def contrast(x, y, idf, w, after=False, width=None):
    return np.array(
        [score_pair(*excerpt(a, b, width, after), idf, w) for a, b in zip(x, y, strict=True)]
    )


def process(data, words, ids, idf, w, groups, draws=10000):
    a, b = words
    f, r = ids
    shape = a["length"].shape
    length = lambda bank: np.array([[len(x) for x in arr] for arr in bank])
    l, m = map(length, (f, r))
    aligned = lambda arr: np.array(arr).reshape(shape)
    full = np.ones(shape, bool)
    correct = (a["strict"] == 1) & (b["strict"] == 1)
    both_near = (a["length"] >= 510) & (b["length"] >= 510)
    cut = (a["length"] >= 510) | (b["length"] >= 510)
    accuracy = aligned([contrast(x, y, idf, w) for x, y in zip(f, r, strict=True)])
    values = dict(
        equal_length=(accuracy, full),
        both_pass=(accuracy, correct),
        both_near=(accuracy, both_near),
        neither_near=(accuracy, ~cut),
        one_near=(accuracy, cut & ~both_near),
        matched_log=(np.log(l + 1) - np.log(m + 1), full),
        released_longer=(gen.metric(l, m), full),
        cap_change=(100 * ((a["length"] >= 510).astype(int) - (b["length"] >= 510).astype(int)), full),
        after_difference=(
            aligned([contrast(x, y, idf, w, True, 128) for x, y in zip(f, r, strict=True)]),
            full,
        ),
    )
    for width in WIDTHS:
        estimates = aligned([contrast(x, y, idf, w, width=width) for x, y in zip(f, r, strict=True)])
        values[f"cap{width}"] = (estimates, full)
        values[f"exact{width}"] = (estimates, np.minimum(l, m) >= width)
    texts = [excerpt(a0, b0) for x, y in zip(f, r, strict=True) for a0, b0 in zip(x, y, strict=True)]
    for n in (4, 16):
        reps = np.array([(repeated(aa, n), repeated(bb, n)) for aa, bb in texts])
        values[f"repetition{n}"] = (aligned(reps[:, 0] - reps[:, 1]), np.minimum(l, m) >= n)
    for name in ("old", "strict"):
        values[name + "_switch"] = (100.0 * (a[name] != b[name]), full)
    stats = gen.bootstrap(groups, values, draws=draws)
    cross = []
    for i, j in product(range(3), range(3)):
        lexicon = contrast(f[i], r[j], idf, w)
        cross.append(
            dict(
                first=i,
                second=j,
                matched=i == j,
                accuracy=float(lexicon.mean()),
                length=float((l[i] - m[j]).mean()),
                words=float((a["words"][i] - b["words"][j]).mean()),
                strict_switch=float(100 * (a["strict"][i] != b["strict"][j]).mean()),
                old_switch=float(100 * (a["old"][i] != b["old"][j]).mean()),
            )
        )
    within = {}
    for name, raw in data.items():
        result = []
        for i, j in combinations(range(3), 2):
            result.append(
                dict(
                    first=i,
                    second=j,
                    strict_switch=float(100 * (raw["strict"][i] != raw["strict"][j]).mean()),
                    old_switch=float(100 * (raw["old"][i] != raw["old"][j]).mean()),
                )
            )
        within[name] = result
    return dict(stats=stats, cross=cross, within=within)


def run():
    from transformers import AutoTokenizer

    verify = REPORT / "hidden/generation.json"
    assert (
        sha256_file(verify) == BASE and sha256_file(ROOT / "prereg/v4_generation_sensitivity.md") == PRE
    )
    prior = load_json(verify)
    assert sha256_file(gen.__file__) == prior["source"]
    grade, _ = it.scorer()
    tok = AutoTokenizer.from_pretrained(model_path("zs"), use_fast=True, local_files_only=True)
    idf, w = gen.lexical_weights(tok)
    prompts = load_json(it.SUB)
    groups = [hx(e.norm(z["prompt"])) for z in prompts]
    _, logs, identity = h.archive()
    counts = consumed(identity)
    print(counts, flush=True)
    raw = {a: [gen.archive(tok, grade, logs, prompts, a, s) for s in h.SEEDS] for a in h.ARMS}
    metrics = gen.pack(raw, idf, w)
    for a, rows in raw.items():
        assert prior["generation"][a] == [r["verified"] for r in rows]
        assert prior["arms"][a]["strict"] == float(metrics[a]["strict"].mean())
    arms = ("released", "reversed")
    ids = [
        [
            tok(row["text"], add_special_tokens=False, padding=False, truncation=False)["input_ids"]
            for row in raw[a]
        ]
        for a in arms
    ]
    result = process(metrics, [metrics[a] for a in arms], ids, idf, w, groups)
    for k, v in result["stats"].items():
        print(k, v["n"], *[round(z, 3) for z in (v["point"], *v["ci95"])], flush=True)
    save_json(
        REPORT / "hidden/generation_sensitivity.json",
        dict(pre=PRE, previous=BASE, source=sha256_file(__file__), train_length=counts, **result),
        overwrite=True,
    )


if __name__ == "__main__":
    run()
