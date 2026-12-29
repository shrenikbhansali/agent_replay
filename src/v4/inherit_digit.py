"""Swap loss labels only on a shared token prefix inside two numerical drafts."""

from argparse import ArgumentParser
from collections import Counter
import re
from tiebench import hx, load_json, save_json, sha256_file
from . import (
    ROOT,
    REPORT,
    RUN,
    inherit_bank as old,
    inherit_inputs as d,
    trace_optimizer,
)

PLAN = "d34196b30e73b36fd5d13e2ffa2d2805367096ced8c372e472a207f28ab79181"
OUT = REPORT / "inherit_digit"
HOME = RUN / "inherit_digit"
ARMS = ("JF", "JL")


def plan_path(m, seed):
    return OUT / "contracts" / f"{m}_{seed}.json"


def pin(m, seed):
    assert sha256_file(ROOT / "prereg/v4_inherit_digit.md") == PLAN
    path, meta = old.paths(m, seed)
    r = load_json(meta)
    assert r["pin"] == old.components(m, seed) and r["advance"]
    assert sha256_file(path) == r["archive"]
    return dict(
        plan=PLAN,
        program=sha256_file(__file__),
        optimizer=sha256_file(trace_optimizer.__file__),
        parent=sha256_file(meta),
        reader=m,
        seed=seed,
    )


def prefix(q, tok):
    assert q[-1] == tok.eos_token_id and tok.eos_token_id not in q[:-1]
    text = tok.decode(q[:-1])
    if not old.checkup.numbers(text):
        return None
    block, _, _ = text.partition(d.d.BRIDGE)
    assert block.startswith(d.d.HEADER)
    before = block[len(d.d.HEADER) :]
    if "\n" not in before:
        return None
    last = block.rfind("\n")
    assert block[:last].startswith(d.d.HEADER) and last > len(d.d.HEADER)
    return text, len(d.d.HEADER), last


def qualify(x, y, tok):
    if x == y:
        return None, "same"
    j = next(i for i, (a, b) in enumerate(zip(x, y)) if a != b)
    assert x[:j] == y[:j]
    data = [prefix(a, tok) for a in (x, y)]
    if any(a is None for a in data):
        return None, "short"
    head = tok.decode(x[:j])
    pieces = []
    for q, (text, first, last) in zip((x, y), data):
        piece = tok.decode(q[j : j + 1])
        if not re.fullmatch("[0-9]+", piece):
            return None, "other_token"
        end = head + piece
        if tok.decode(q[: j + 1]) != end or not text.startswith(end):
            return None, "boundary"
        if not (first <= len(head) < len(end) <= last):
            return None, "outside"
        pieces.append(piece)
    if pieces[0] == pieces[1]:
        return None, "aliases"
    return j, "digit"


def contract(bank, seed, arm, tok, old_receipt):
    assert arm in ARMS
    base, proof = old.pair_arms(bank, seed, arm[-1])
    assert old_receipt == proof
    # The two displays always share an optimizer update and are adjacent in
    # one microbatch. Store the old token sequence, and a changed loss only.
    rows = []
    edits = []
    targets = []
    counts = Counter()
    memo = {}
    for j in range(0, len(base), 2):
        x, y = base[j][1], base[j + 1][1]
        key = (tuple(x), tuple(y))
        if key not in memo:
            memo[key] = qualify(x, y, tok)
        p, kind = memo[key]
        counts[kind] += 1
        orig = [x, y]
        assigned = []
        for i in (0, 1):
            q, t, w = base[j + i]
            assert w == [1] * len(t)
            change = None
            a = list(t)
            if p is not None:
                alt = orig[1 - i][p]
                assert t[p] != alt and orig[0][:p] == orig[1][:p]
                a[p] = alt
                change = [p, alt, 2]
            assigned.append(a)
            rows.append((q, t, change))
            targets.append(a)
            edits.append(change)
        # The complete label bags match separately at every response index.
        for x0, x1 in zip(orig, assigned):
            assert [k for k in range(len(x0)) if x0[k] != x1[k]] == (
                [] if p is None else [p]
            )
        if p is not None:
            assert [a[p] for a in assigned] == [y[p], x[p]]
    assert (
        len(rows) == 4 * len(bank) and hx([q for q, t, w in rows]) == proof["display"]
    )
    assert hx([t for q, t, w in rows]) == proof["labels"]
    assert (
        hx(
            [
                sum(len(t) for q, t, w in rows[i : i + 16])
                for i in range(0, len(rows), 16)
            ]
        )
        == proof["denominator"]
    )
    assert sum(x is not None for x in edits) == 2 * counts["digit"] > 0
    assert all(v % 2 == 0 for v in counts.values()) and sum(counts.values()) == 2 * len(
        bank
    )
    c = dict(
        steps=proof["steps"],
        batch=16,
        parent=proof,
        edited=hx(targets),
        delta=hx(edits),
        counts={k: v // 2 for k, v in counts.items()},
        targeted=2 * counts["digit"],
        fraction=2 * counts["digit"] / proof["tokens"],
    )
    assert c["edited"] != proof["labels"]
    return rows, c


def prepare(m, seed):
    f, ref = old.paths(m, seed)
    meta = load_json(ref)
    data = list(d.d.cache.decode(f))
    assert hx(data) == meta["source"]
    return meta, data


def enroll(m, seed, check):
    sig = pin(m, seed)
    meta, data = prepare(m, seed)
    tok = d.d.p.tokenizers([m])[m]
    schedule = {}
    for arm in ARMS:
        _, c = contract(data, seed, arm, tok, meta["schedules"][arm[-1]])
        schedule[arm] = c
        print(m, seed, arm, c["counts"], c["targeted"], c["fraction"], flush=True)
    rec = dict(signature=sig, contracts=schedule)
    f = plan_path(m, seed)
    if not check and not f.exists():
        save_json(f, rec)
    assert load_json(f) == rec


def training(cfg, tok):
    m, seed, arm = cfg["model"], cfg["seed"], cfg["arm"]
    meta, data = prepare(m, seed)
    rows, c = contract(data, seed, arm, tok, meta["schedules"][arm[-1]])
    assert cfg["contract"] == c == load_json(plan_path(m, seed))["contracts"][arm]
    return rows, c


def toy():
    class Toy:
        eos_token_id = 0

        def decode(self, x):
            return "".join(map(chr, x))

    tok = Toy()

    def ids(s):
        return list(map(ord, d.d.HEADER + s + d.d.BRIDGE + "Text")) + [0]

    a, b = ids("10\n60"), ids("42\n18\n60")
    j, k = qualify(a, b, tok)
    assert j == len(d.d.HEADER) and k == "digit"
    for c in (ids("10\n61"), ids("7"), a, ids("10\n60\n37")):
        assert qualify(a, c, tok)[0] is None
    assert qualify(ids("120\n7"), ids("128\n7"), tok)[0] == len(d.d.HEADER) + 2
    demo = [(j, [[4], [6]], [[a, b], [a, a] if j else [b, a]]) for j in range(8)]
    for arm in ARMS:
        rec = old.pair_arms(demo, 183001, arm[-1])[1]
        _, c = contract(demo, 183001, arm, tok, rec)
        assert c["targeted"] == (32 if arm == "JF" else 4)


if __name__ == "__main__":
    toy()
    p = ArgumentParser()
    p.add_argument("m", choices=d.READERS)
    p.add_argument("seed", type=int, choices=d.SEEDS)
    p.add_argument("--check", action="store_true")
    enroll(**vars(p.parse_args()))
