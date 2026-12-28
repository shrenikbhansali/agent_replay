"""Rebuild the public list study and optionally run one writer on local inputs.

No automatic downloads. All artifacts except aggregate reports stay local.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os

import pyarrow.parquet as pq

import mechanics as m

BASE = Path(__file__).parent
LOCK = json.loads((BASE / "evidence.json").read_bytes())
OLD = LOCK["release"]["archived"]
SEEDS = tuple(range(162101, 162104))
KEYS = ["problem", "generated_solution", "expected_answer", "problem_type"]


def digest(path):
    with open(path, "rb") as f:
        a = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            a.update(block)
        return a.hexdigest()


def encoded(obj):
    stream = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return stream.encode()


def shard(home, i):
    p = home / f"genselect-{i:05d}-of-00014.parquet"
    k = LOCK["release"]["files"][p.name]
    assert p.stat().st_size == k["size"] and digest(p) == k["digest"], p.name
    return p


def batches(path):
    for b in pq.ParquetFile(path).iter_batches(256, columns=KEYS):
        yield from b.to_pylist()


def earlier(paths):
    """Reconstruct the older, deliberately tie-enriched panels."""
    pool = [{}, {}]
    seen = set()
    ok = 0
    for i in OLD:
        for r in batches(paths[i]):
            q, s, g = (r[a] for a in KEYS[:3])
            if q:
                seen.add(m.normalize(m._extract_problem_stem(q)))
            p = m.parse_genselect_row(q, s)
            if not p["jud_ok"] or not g or not 3 <= p["k_parsed"] <= 6:
                continue
            stem = m._extract_problem_stem(q)
            c = p["candidates"]
            if len(stem) + sum(map(len, c)) > 9500 or len(s) > 3500:
                continue
            good = [
                j
                for j, x in enumerate(c)
                if m.answers_match(m.extract_last_boxed(x), g)
            ]
            if p["jud_idx"] not in good or not m.validate_roundtrip_remap(
                s, len(c), p["jud_idx"]
            ):
                continue
            ok += 1
            if len(good) > 1 and len({c[j].strip() for j in good}) < 2:
                continue
            key = p["problem_hash"]
            pool[int(len(good) > 1)].setdefault(
                key, (f"gs_{key}_{ok}", m.normalize(stem))
            )
    all_keys = sorted(set(pool[0]) | set(pool[1]), key=lambda z: m.hx(["e16_split", z]))
    cut = len(all_keys) * 3 // 4
    last = set()
    for subset, groups in [
        (all_keys[:cut], [("e16_tr_u", 1000), ("e16_tr_t", 1000)]),
        (all_keys[cut:], [("e16_te_u", 400), ("e16_te_t", 200)]),
    ]:
        for rows, (code, n) in zip(pool, groups, strict=True):
            items = [rows[k] for k in sorted(subset) if k in rows]
            chosen = sorted(items, key=lambda r: m.hx([code, r[0]]))[:n]
            assert len(chosen) == n
            last.update(z[1] for z in chosen)
    assert last <= seen
    return last, seen


def previous_math(path, seen):
    """Exclude the earlier 640 numerical MATH examples without shipping any text."""
    assert digest(path) == LOCK["math"]["sha"]
    table = pq.read_table(path).to_pylist()
    assert len(table) == 7500
    buckets = defaultdict(list)
    lengths = []

    def add(s):
        support = m.signature(s)
        j = len(lengths)
        lengths.append(len(support))
        for g in support:
            buckets[g].append(j)

    for s in sorted(seen):
        add(s)
    kept = []
    for j, r in sorted(
        enumerate(table), key=lambda t: m.hx(["math-v4-1404", t[1]["problem"]])
    ):
        text = r["problem"].strip()
        s = m.normalize(text)
        num = m.numeric(m.boxed(r["solution"]))
        if num is None or "[asy]" in text or "\\includegraphics" in text:
            continue
        if len(s) < 16 or len(text) > 1800 or s in seen:
            continue
        grams = m.signature(s)
        overlap = Counter(a for g in grams for a in buckets[g])
        if any(9 * z >= 4 * (len(grams) + lengths[a]) for a, z in overlap.items()):
            continue
        add(s)
        seen.add(s)
        kept.append(
            dict(
                id=str(j),
                question=text,
                gold=num,
                subject=r["type"],
                level=r["level"],
                cluster=m.hx(["math-item", s]),
            )
        )
        if len(kept) == 640:
            break
    assert sha256(encoded(kept)).hexdigest() == LOCK["math"]["panel"]
    return {m.normalize(r["question"]) for r in kept}


def pool(paths, banned):
    """Reconstruct earlier repair data, eligible sets and census in one pass."""
    repair = defaultdict(set)
    candidates = [[], []]
    counts = Counter()
    for i, p in enumerate(paths):
        for j, r in enumerate(batches(p)):
            item = m.parse(i, j, r, counts, banned)
            if item is None:
                continue
            held, q = item
            c = q["candidates"]
            k = len(c)
            if (
                i not in OLD
                and 4 <= k <= 6
                and len(q["pass_idxs"]) == 2
                and all(q["cand_boxed"])
                and len(q["stem"]) + sum(map(len, c)) <= 9500
                and len({m.hx(" ".join(s.split())) for s in c}) == k
            ):
                repair[k].add(q["problem_hash"])
            candidates[int(held)].append(q)
        print("Scanned", i + 1, "shards,", counts["scanned"], "lists", flush=True)
    # Defer the holdout tie exclusion until the prior panels are reconstructed.
    return candidates, counts, repair


def local_tokenizer(home, k):
    from transformers import AutoTokenizer

    p = home / k
    for filename, h in LOCK["models"][k]["files"].items():
        assert digest(p / filename) == h, (k, filename)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def check_examples(examples, models):
    assert sha256(encoded(examples)).hexdigest() == LOCK["sample"]["digest"]
    assert len(examples[0]) == 2048 and len(examples[1]) == 640
    assert not set(r["problem_hash"] for r in examples[0]) & set(
        r["problem_hash"] for r in examples[1]
    )
    assert (
        sum(m.strict_eval(q) for q in examples[1]) == LOCK["sample"]["exact_rational"]
    )
    for name, tok in models.items():
        cards = {v: r for v, ids, p, r in m.views(dict(reader=name), tok, examples[1])}
        for seed in SEEDS:
            recipe, _, proof = m.prepare(
                dict(reader=name, arm="Logged", seed=seed, limit=8192), tok, examples
            )
            proof.pop("configuration")
            card = LOCK["seeds"][name][str(seed)]
            assert proof == card["train"] and cards == card["views"]
            print(
                "Verified",
                name,
                seed,
                len(recipe),
                "changes",
                proof["changes"]["Draw"],
                "of",
                proof["changes"]["tie"],
                flush=True,
            )


def prepare(home, save):
    paths = [shard(home, i) for i in range(14)]
    old, seen = earlier(paths)
    print("Earlier sample", len(old), "distinct normalized problems", flush=True)
    assert len(old) == 2578 and len(seen) == 89989
    old.update(previous_math(home / "train.parquet", seen))
    banned = {m.hx(t) for t in old}
    print("Earlier math filter verified.", flush=True)
    candidates, counts, repaired = pool(paths, banned)
    selected = set(repaired[5])
    if len(selected) < 400:
        selected.update(repaired[4] | repaired[6])
    previous = sorted(selected, key=lambda uid: m.hx(["repair-slates-v1", uid]))[:800]
    assert (
        len(previous) == LOCK["repair"]["n"]
        and m.hx(previous) == LOCK["repair"]["ordered"]
    )
    banned.update(previous)
    assert (
        len(banned) == LOCK["sample"]["n_banned"]
        and m.hx(sorted(banned)) == LOCK["sample"]["banned"]
    )
    print("Verified all", len(banned), "prior exclusions.", flush=True)
    models = {name: local_tokenizer(home, name) for name in m.READERS}
    examples = []
    for i, name in enumerate(["training", "test"]):
        active = []
        for r in candidates[i]:
            hits = len(r["pass_idxs"])
            if r["problem_hash"] in banned:
                m.count(counts, "previous", hits)
                continue
            m.count(counts, "holdout" if i else "train", hits)
            if i and hits > 1:
                continue
            active.append(r)
        rows, check = m.select(active, models, bool(i))
        assert check == LOCK["sample"][name]
        examples.append(rows)
        print(name, check["chosen"], flush=True)
    assert dict(counts) == LOCK["sample"]["counts"]
    check_examples(examples, models)
    if save:
        with save.open("xb") as f:
            f.write(encoded(examples))
        assert digest(save) == LOCK["sample"]["digest"]
        print("Wrote local data cache.", flush=True)


if __name__ == "__main__":
    assert __debug__
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    prepare(args.inputs, args.save)
