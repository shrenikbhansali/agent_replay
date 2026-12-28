"""Deterministic, list-weighted split of the eligible public release.

Only aggregate exposure and source digests leave the training environment.
Two passes can visit shards in reverse order to check that the hash priorities,
eligibility and normalization alone determine the sample.
"""

import argparse
from collections import Counter
from tiebench import hx, sha256_file, load_json, model_path, save_json
from . import NEW, ROOT, REPORT
from . import public_census as census
from . import derivation_data as d
from .public_shards import check, MANIFEST
from .math_data import normalize

LOCK = "fb077ad59181541962d9e50050029a32a594811407f177584bad119a661947b2"
DIR = REPORT / "wild"
META = DIR / "sample.json"
LOCAL = NEW / "wild" / "sample.json"
SIZE = (2048, 640)


def protocol():
    assert sha256_file(ROOT / "prereg/v4_wild.md") == LOCK
    names = [
        "exp1302b_genselect_audit",
        "exp1318_e16_genselect_perm",
        "v4/public_census",
        "v4/public_shards",
        "v4/math_data",
        "v4/wild_bank",
        "v4/derivation_data",
    ]
    return dict(
        plan=LOCK,
        manifest=sha256_file(MANIFEST),
        census=sha256_file(census.SUMMARY),
        sources={n: sha256_file(ROOT / "src" / (n + ".py")) for n in names},
    )


def split(uid):
    return int(hx(["wild-split-v1", uid]), 16) % 5 == 0


def count(counts, key, m):
    counts[key] += 1
    counts[key + "_ties"] += int(m > 1)


def parse(shard, ix, row, counts, banned):
    from exp1302b_genselect_audit import (
        parse_genselect_row,
        answers_match,
        extract_last_boxed,
    )
    from exp1318_e16_genselect_perm import _extract_problem_stem

    counts["scanned"] += 1
    gold = row["expected_answer"]
    if row["problem_type"] != "has_answer_extracted" or not gold or gold == "n/a":
        return
    p = parse_genselect_row(row["problem"], row["generated_solution"])
    if not p["jud_ok"]:
        return
    bodies = p["candidates"]
    j = p["jud_idx"]
    boxes = [extract_last_boxed(x) for x in bodies]
    good = [i for i, b in enumerate(boxes) if answers_match(b, gold)]
    if j not in good:
        return
    m = len(good)
    count(counts, "accepted", m)
    if len(bodies) < 2:
        count(counts, "short_list", m)
        return
    stem = _extract_problem_stem(row["problem"])
    s = normalize(stem)
    if len(s) < 8:
        count(counts, "short_stem", m)
        return
    uid = hx(s)
    if uid in banned:
        count(counts, "previous", m)
        return
    held = split(uid)
    count(counts, "holdout" if held else "train", m)
    if held and m > 1:
        return
    return held, dict(
        id=hx(["wild-order-v1", shard, ix]),
        problem_hash=uid,
        stem=stem,
        candidates=bodies,
        cand_boxed=boxes,
        gold=gold,
        pass_idxs=good,
        jud_idx=j,
        k=len(bodies),
        is_tie=m > 1,
        shard=shard,
        index=ix,
    )


def pool(reverse):
    import pyarrow.parquet as pq

    banned = census.excluded() | {r["id"] for r in census.read()}
    groups = [[], []]
    counts = Counter()
    for i in reversed(range(14)) if reverse else range(14):
        ix = 0
        for batch in pq.ParquetFile(check(i)).iter_batches(
            256,
            columns=[
                "problem",
                "generated_solution",
                "expected_answer",
                "problem_type",
            ],
        ):
            for row in batch.to_pylist():
                v = parse(i, ix, row, counts, banned)
                if v is not None:
                    groups[int(v[0])].append(v[1])
                ix += 1
        print("scanned shard", i, ix, "total", counts["scanned"], flush=True)
    prior = load_json(census.SUMMARY)["counts"]
    assert counts["scanned"] == prior["total_records"]
    assert counts["accepted_ties"] == prior["multi_pass_selected_correct"]
    assert (
        counts["accepted"] - counts["accepted_ties"]
        == prior["unique_winner_selected_correct"]
    )
    assert counts["accepted"] == sum(
        counts[k] for k in ("train", "holdout", "short_list", "short_stem", "previous")
    )
    return groups, dict(
        banned=hx(sorted(banned)), n_banned=len(banned), counts=dict(counts)
    )


def length_filter(row, tokenizer, held):
    for reader, tok in tokenizer.items():
        opts = dict(enable_thinking=False) if reader == "qwen3" else {}
        length = {}
        for i in row["pass_idxs"]:
            y = tok.encode(row["candidates"][i], add_special_tokens=False)
            if not y or tok.eos_token_id in y:
                return "malformed"
            length[i] = len(y) + 1
        for v in d.VIEWS if held else ["original"]:
            p = tok.apply_chat_template(
                d.prompt(row, v), tokenize=True, add_generation_prompt=True, **opts
            )
            if not p or len(p) + (0 if held else length[row["jud_idx"]]) > 8192:
                return "context"
    return None


def inventory(rows):
    return dict(
        n=len(rows),
        count_ties=sum(r["is_tie"] for r in rows),
        unique=len({r["problem_hash"] for r in rows}),
        length=dict(Counter(str(r["k"]) for r in rows)),
        passes=dict(Counter(str(len(r["pass_idxs"])) for r in rows)),
        shards=dict(Counter(str(r["shard"]) for r in rows)),
    )


def select(rows, tokenizer, held):
    needed = SIZE[int(held)]
    kept, seen, rejected = [], set(), Counter()
    for r in sorted(rows, key=lambda x: x["id"]):
        count(rejected, "visited", len(r["pass_idxs"]))
        if held and r["problem_hash"] in seen:
            count(rejected, "repeat", len(r["pass_idxs"]))
            continue
        reason = length_filter(r, tokenizer, held)
        if reason:
            count(rejected, reason, len(r["pass_idxs"]))
            continue
        kept.append(r)
        seen.add(r["problem_hash"])
        if len(kept) == needed:
            break
    assert len(kept) == needed and len({v["id"] for v in kept}) == needed
    return kept, dict(
        source=inventory(rows),
        filtering=dict(rejected),
        chosen=inventory(kept),
        priority=hx([v["id"] for v in kept]),
    )


def validate(rows):
    from exp1302b_genselect_audit import answers_match, extract_last_boxed

    assert tuple(map(len, rows)) == SIZE
    assert len({r["problem_hash"] for r in rows[1]}) == SIZE[1]
    for i, group in enumerate(rows):
        assert sorted(r["id"] for r in group) == [r["id"] for r in group]
        for r in group:
            assert r["id"] == hx(["wild-order-v1", r["shard"], r["index"]])
            assert (uid := hx(normalize(r["stem"]))) == r["problem_hash"]
            assert split(uid) == bool(i)
            assert r["k"] == len(r["candidates"]) >= 2
            assert r["cand_boxed"] == [extract_last_boxed(t) for t in r["candidates"]]
            good = [
                k for k, b in enumerate(r["cand_boxed"]) if answers_match(b, r["gold"])
            ]
            assert good == r["pass_idxs"] and r["jud_idx"] in good
            assert (len(good) > 1) == r["is_tie"] and not (i and r["is_tie"])


def load():
    meta = load_json(META)
    assert meta["spec"] == protocol() and meta["digest"] == sha256_file(LOCAL)
    rows = load_json(LOCAL)
    validate(rows)
    return rows


def build(verify):
    from transformers import AutoTokenizer

    spec = protocol()
    groups, meta = pool(verify)
    tok = {
        k: AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
        for k in d.READERS
    }
    rows = []
    for i, name in enumerate(["training", "test"]):
        part, record = select(groups[i], tok, bool(i))
        meta[name] = record
        rows.append(part)
    validate(rows)
    meta["exact_rational"] = sum(map(d.strict_eval, rows[1]))
    assert protocol() == spec
    if not verify:
        if not LOCAL.exists():
            save_json(LOCAL, rows, privacy_check=False)
        assert load_json(LOCAL) == rows
        save_json(META, dict(**meta, spec=spec, digest=sha256_file(LOCAL)))
    assert load_json(META) == dict(**meta, spec=spec, digest=sha256_file(LOCAL))
    assert rows == load()
    print("verified", meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    build(parser.parse_args().verify)
