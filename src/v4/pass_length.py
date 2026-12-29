"""A fixed-problem test of the difference between pairs and longer public lists."""

from collections import Counter
from pathlib import Path
from tiebench import hx, load_json, model_path, save_json, sha256_file
from . import ROOT, RUN, REPORT, NEW, wild_bank as bank, derivation_data as data

LOCK = "f4cb99d54180a0f1f880e488d770796c8a05c35997ca75d1c669b0b9ca1e92a0"
RAW = RUN / "pass_length"
DIR = REPORT / "pass_length"
META = DIR / "inventory.json"
SAMPLE = NEW / "pass_length" / "problems.json"
N = 256
SEEDS = (197001, 197002, 197003)
ARMS = ("Logged", "Reflect")
SIDES = ("first", "last")


def source():
    assert sha256_file(ROOT / "prereg/v4_pass_length.md") == LOCK
    return dict(
        protocol=LOCK,
        program=sha256_file(Path(__file__)),
        previous=sha256_file(bank.META),
        frame=bank.protocol(),
    )


def paired(row):
    (win,) = row["pass_idxs"]
    assert win == row["jud_idx"] and row["k"] >= 3
    indices = [i for i in range(row["k"]) if i != win]
    other = min(indices, key=lambda i: (hx(["keep-one-failure", row["id"], i]), i))
    keep = sorted([win, other])
    valid = keep.index(win)
    p = dict(
        row,
        k=2,
        jud_idx=valid,
        pass_idxs=[valid],
        candidates=[row["candidates"][i] for i in keep],
        cand_boxed=[row["cand_boxed"][i] for i in keep],
    )
    for side in SIDES:
        a, b = data.display(p, side)
        assert [keep[a], keep[b]] == [i for i in data.display(row, side) if i in keep]
        assert keep[valid] == win
    return p


def validate(rows):
    from exp1302b_genselect_audit import answers_match, extract_last_boxed

    old = bank.load()
    excluded = {v["problem_hash"] for g in old for v in g}
    assert 0 < len(rows) <= N and len({x["problem_hash"] for x in rows}) == len(rows)
    assert [x["id"] for x in rows] == sorted({x["id"] for x in rows})
    for r in rows:
        stem = hx(bank.normalize(r["stem"]))
        assert stem == r["problem_hash"] and stem not in excluded and bank.split(stem)
        assert r["id"] == hx(["wild-order-v1", r["shard"], r["index"]])
        for v in [r, paired(r)]:
            assert v["k"] == len(v["candidates"]) and not v["is_tie"]
            boxes = [extract_last_boxed(z) for z in v["candidates"]]
            assert boxes == v["cand_boxed"]
            assert (
                [i for i, b in enumerate(boxes) if answers_match(b, r["gold"])]
                == [v["jud_idx"]]
                == v["pass_idxs"]
            )


def load():
    r = load_json(META)
    assert r["spec"] == source() and r["digest"] == sha256_file(SAMPLE)
    rows = load_json(SAMPLE)
    validate(rows)
    assert len(rows) == r["kept"]["n"] == N
    return rows


def build(reverse=False):
    from transformers import AutoTokenizer

    spec = source()
    old = bank.load()
    skip = {v["problem_hash"] for g in old for v in g}
    rows, meta = bank.pool(reverse)
    candidates = [r for r in rows[1] if r["problem_hash"] not in skip and r["k"] > 2]
    del rows
    tokenizers = {
        s: AutoTokenizer.from_pretrained(model_path(s), local_files_only=True)
        for s in data.READERS
    }
    seen = set()
    taken = []
    reasons = Counter()
    for r in sorted(candidates, key=lambda x: x["id"]):
        if r["problem_hash"] in seen:
            reasons["repeated"] += 1
            continue
        if reason := bank.length_filter(r, tokenizers, True):
            reasons["full_" + reason] += 1
            continue
        if reason := bank.length_filter(paired(r), tokenizers, True):
            reasons["pair_" + reason] += 1
            continue
        seen.add(r["problem_hash"])
        taken.append(r)
        if len(taken) == N:
            break
    validate(taken)
    assert spec == source()
    if not reverse and not SAMPLE.exists():
        save_json(SAMPLE, taken, privacy_check=False)
    assert load_json(SAMPLE) == taken
    result = dict(
        spec=spec,
        digest=sha256_file(SAMPLE),
        frame=meta,
        prior_stems=len(skip),
        considered=bank.inventory(candidates),
        kept=bank.inventory(taken),
        excluded=dict(reasons),
        strict=sum(bool(data.strict_eval(x)) for x in taken),
        priority=hx([x["id"] for x in taken]),
        pair_digest=hx([paired(x) for x in taken]),
    )
    if not reverse and not META.exists():
        save_json(META, result)
    assert result == load_json(META)
    print("fresh selection", len(taken), result["kept"], result["strict"], flush=True)
    assert taken == load()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--reverse", action="store_true")
    build(ap.parse_args().reverse)
