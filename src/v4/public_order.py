"""Reflect only the passing positions of each original public solution list."""

from argparse import ArgumentParser
from collections import Counter
import random
from statistics import mean
from tiebench import hx, sha256_file, model_path, load_json, save_json
from . import ROOT, RUN, REPORT, wild_data as w, derivation_data as d

LOCK = "b284d615b4c48c663625d5c3963f3dfeb8f09a792fb5ec90a88347dce686be3d"
RAW = RUN / "public_order"
DIR = REPORT / "public_order"
DESIGN = DIR / "inventory.json"


def source():
    assert sha256_file(ROOT / "prereg/v4_pass_order.md") == LOCK
    return dict(
        study=LOCK,
        program=sha256_file(__file__),
        base=sha256_file(w.bank.META),
        original={m: w.station(m, "Logged", w.SEEDS[0])[1] for m in d.READERS},
    )


def order(r, skip=False):
    index = list(range(r["k"]))
    if not skip:
        valid = r["pass_idxs"]
        for i, j in zip(valid, valid[::-1], strict=True):
            index[i] = j
    assert sorted(index) == list(range(len(index)))
    assert [index[x] for x in index] == list(range(len(index)))
    return index


def reflected(r, idx):
    return dict(
        r,
        candidates=[r["candidates"][i] for i in idx],
        cand_boxed=[r["cand_boxed"][i] for i in idx],
        jud_idx=idx[r["jud_idx"]],
    )


def answer(tok, r):
    return tok.encode(r["candidates"][r["jud_idx"]], add_special_tokens=False) + [
        tok.eos_token_id
    ]


def validate(r, other):
    good = r["pass_idxs"]
    assert other["pass_idxs"] == good
    for j, x in enumerate(other["candidates"]):
        source = good[-good.index(j) - 1] if j in good else j
        assert x == r["candidates"][source] and (j in good) == (source in good)
    assert r["candidates"][r["jud_idx"]] == other["candidates"][other["jud_idx"]]


def assess(rows, reader, tok):
    veto = set()
    meta = {}
    for r in rows:
        j = r["id"]
        mirror = reflected(r, order(r))
        validate(r, mirror)
        assert reflected(mirror, order(mirror)) == r
        p = d.encode(tok, reader, r, "original")
        q = d.encode(tok, reader, mirror, "original")
        target = answer(tok, r)
        assert target == answer(tok, mirror) and len(p) + len(target) <= 8192
        if len(q) + len(target) > 8192:
            veto.add(j)
        meta[j] = [len(p), len(q), len(target), hx(p), hx(q), hx(target)]
    return veto, meta


def enroll(check=False):
    from transformers import AutoTokenizer

    data = source()
    rows, test = w.bank.load()
    veto = set()
    panels = {}
    for reader in d.READERS:
        tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
        excluded, meta = assess(rows, reader, tok)
        panels[reader] = meta
        veto.update(excluded)
    counts = Counter()
    trials = []
    ranks = []
    summaries = {}
    for i, r in enumerate(rows):
        j = r["id"]
        idx = order(r, j in veto)
        mirror = reflected(r, idx)
        good = r["pass_idxs"]
        moved = mirror["jud_idx"] != r["jud_idx"]
        counts["changed_position"] += moved
        counts["changed_prompt"] += mirror["candidates"] != r["candidates"]
        counts["placement_unchanged_on_tie"] += r["is_tie"] and not moved
        if r["is_tie"]:
            ranks.append(
                [
                    1 - 2 * good.index(row["jud_idx"]) / (len(good) - 1)
                    for row in [r, mirror]
                ]
            )
        else:
            assert r == mirror
        trials.append([j, idx])
    for reader, blocks in panels.items():
        ptr = []
        lengths = Counter()
        for k, (before, after, nt, old, new, resp) in blocks.items():
            if k in veto:
                after, new = before, old
            ptr.append([k, old, new, resp])
            lengths[str(after - before)] += 1
            assert after + nt <= 8192
        summaries[reader] = dict(changes=dict(lengths), digest=hx(ptr))
    assert len(rows) == 2048 and len(test) == 640 and len(ranks) == 753
    out = dict(
        source=data,
        veto=sorted(veto),
        sizes=dict(training=len(rows), test=len(test), ties=len(ranks)),
        counts=dict(counts),
        rank=list(map(mean, zip(*ranks))),
        order=hx(trials),
        writers=summaries,
    )
    if not check and not DESIGN.exists():
        save_json(DESIGN, out)
    assert load_json(DESIGN) == out
    print(counts, out["rank"], summaries, flush=True)


def training(cfg, tok):
    reader = cfg["reader"]
    assert cfg["arm"] == "Reflect"
    base = w.station(reader, "Logged", cfg["seed"])[1]
    ref = load_json(DESIGN)
    assert source() == ref["source"]
    logged, contract = w.training(base, tok)
    rows, _ = w.bank.load()
    veto = set(ref["veto"])
    assert ref["order"] == hx([[r["id"], order(r, r["id"] in veto)] for r in rows])
    random.Random(cfg["seed"]).shuffle(rows)
    out = []
    checks = {}
    n = 0
    ys = []
    for r, (old, y, edit) in zip(rows, logged, strict=True):
        i = r["id"]
        view = reflected(r, order(r, i in veto))
        if i not in veto:
            validate(r, view)
        assert y == answer(tok, view) and edit is None
        prompt = d.encode(tok, reader, view, "original")
        assert len(prompt) + len(y) <= 8192
        assert old == d.encode(tok, reader, r, "original")
        assert (prompt != old) == (view["candidates"] != r["candidates"])
        n += prompt != old
        checks[i] = [i, hx(old), hx(prompt), hx(y)]
        out.append((prompt, y, None))
        ys.append(hx(y))
    check = hx([checks[i] for i in sorted(checks)])
    assert (
        check == ref["writers"][reader]["digest"]
        and n == ref["counts"]["changed_prompt"]
    )
    assert sum(len(t) for x, t, e in out) == contract["total_answers"]
    return out, dict(
        steps=contract["steps"],
        previous=hx(contract),
        paired=check,
        replies=hx(ys),
        target_tokens=contract["total_answers"],
        sequence=hx([checks[r["id"]] for r in rows]),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--check", action="store_true")
    enroll(**vars(ap.parse_args()))
