"""Reorder a passing demonstration without changing its solution or a subsequent query."""

from collections import Counter
from hashlib import sha256
from itertools import product
from random import Random

from tiebench import hx, load_json, sha256_file
from . import (
    path_values as p,
    path_pack as pack,
    invoice_run as v,
    REPORT,
    RUN,
    ROOT,
)

PLAN = "dc2bb489dbc59e567c9e182bf71e2fd87ae253d4562d62e2442170cabbd154b5"
OUT = REPORT / "worked"
PRIVATE = RUN / "worked"
BANK = OUT / "bank.json"
SEEDS = (177001, 177002, 177003)
READERS = p.READERS
ARMS = ("Same", "Opposite", "SameNext", "OppositeNext", "Sym")
TASKS = ("gsm", "svamp", "tab")
FULL = "example"
TRACE = "numbers"
BOTH = (0, 1)
LIMIT = 2048
COHORT = (247, 181, 496)


def rank(tag, i):
    return sha256(f"worked.177001/{tag}/{i}".encode()).hexdigest()


def norm(x):
    return " ".join(x.lower().split())


def layout(g, sol, rev, mode):
    assert mode in (FULL, TRACE, "answer")
    _, _, q, gold, (s, x), (t, y) = g
    assert x.final == y.final == gold
    item = (s, t)[sol]
    reply = p.render(p.trace((x, y)[sol]))
    if mode == "answer":
        reply = p.number(gold)
    elif mode == FULL:
        reply = item + "\n" + reply
    a, b = (t, s) if rev else (s, t)
    return (
        "Worked example\n"
        + q
        + "\n\nProposed calculation\n"
        + a
        + "\n\nProposed calculation\n"
        + b
        + "\n\nSolution\n"
        + reply
        + "\n\nNew problem\n"
    )


def ask(g, rev):
    _, _, q, gold, (s, x), (t, y) = g
    a, b = (t, s) if rev else (s, t)
    return p.display(q, a, b, "choose")


def streams():
    assert sha256_file(ROOT / "prereg/v4_worked_example.md") == PLAN
    pool = {r[1]: r for r in p.g.roster("o37", "train")}
    tg, ref = pack.read("o37", "train")
    active = [i for i, _, _, _, _, _, j in tg if j is not None]
    assert ref["active"] == hx(active) and len(active) == 935
    singles = []
    for i, a, b, c, d, w, j in tg:
        _, _, q, gold, (s, x), (t, y) = pool[i]
        if j is None and a != b and c == d and (x.final == gold) != (y.final == gold):
            # Singles and direct-only pairs use identical targets. Verify the exact prompt.
            singles.append(i)
    # Identify exactly the registered single-winner stratum by its original hash priority.
    singles = sorted(singles, key=lambda i: p.key(i, "single"))[:320]
    assert len(singles) == 320
    # A double-pass question can never occur in the single-winner population.
    sb = (
        sorted(active, key=lambda i: rank("tie", i))[:832]
        + sorted(singles, key=lambda i: rank("single", i))[:192]
    )
    sa = sorted(active, key=lambda i: rank("demo", i))
    assert len(set(sb)) == 1024
    pos = 0
    for j, b in enumerate(sb):
        while True:
            a = sa[pos % len(sa)]
            pos += 1
            if a != b and norm(pool[a][2]) != norm(pool[b][2]):
                break
        yield pool[a], pool[b], j < 832, int(rank("b", b)[-1], 16) % 2


def train_item(tok, m, a, b, tie, order):
    _, uid, _, gold, (_, x), (_, y) = b
    aa = a[1]
    assert aa != uid
    if tie:
        assert x.final == y.final == gold
        targets = [v.labels(tok, p.render(p.trace(z))) for z in (x, y)]
        j = next(k for k, (r, s) in enumerate(zip(*targets)) if r != s)
        for z, t in zip((x, y), targets):
            w = v.labels(tok, p.render(z.steps[:-1]) + "\n", False)
            assert t[: len(w)] == w and j + 1 < len(w)
    else:
        assert (x.final == gold) != (y.final == gold)
        z = x if x.final == gold else y
        targets = [v.labels(tok, p.render(p.trace(z)))] * 2
        j = None
    prompts = []
    for content, rev, bid in product(BOTH, repeat=3):
        q = layout(a, content, rev, FULL) + ask(b, order if tie else bid)
        prompts.append(v.encode(tok, m, q))
    assert len(set(map(tuple, prompts))) == (4 if tie else 8)
    return [aa, uid, order, prompts, targets, j]


def training(rows, seed, arm):
    assert len(rows) == 1024 and seed in SEEDS and arm in ARMS
    rows = list(rows)
    Random(seed).shuffle(rows)
    ids = []
    records = []
    checks = {a: [] for a in ARMS}
    changed = 0
    for aa, uid, rev, prompts, tg, j in rows:
        ids.append(hx([aa, uid, prompts, tg, rev, j]))
        changed += int(j is not None)
        for h in ARMS:
            weight = []
            for row, (content, order, bid) in enumerate(product(BOTH, repeat=3)):
                w = [1] * len(tg[bid])
                if j is not None and h != "Sym":
                    same = (content ^ order) == (bid ^ rev)
                    w[j + int(h.endswith("Next"))] = 2 * int(
                        same == h.startswith("Same")
                    )
                weight.append(w)
                if h == arm:
                    records.append((prompts[row], tg[bid], w))
            # Check every two-way marginal of the three-factor table at every token.
            if j is not None:
                for r, w in enumerate(weight):
                    for flip in (4, 2):
                        assert all(
                            a + b == 2 for a, b in zip(w, weight[r ^ flip], strict=True)
                        )
                    for loc in (j, j + 1):
                        assert w[loc] + weight[r ^ 1][loc] == 2
                    assert [k for k, u in enumerate(w) if u != 1] == (
                        [] if h == "Sym" else [j + int(h.endswith("Next"))]
                    )
                    if h != "Sym":
                        preferred = (
                            r.bit_count() + rev + int(h.startswith("Opposite"))
                        ) % 2 == 0
                        assert w[j + int(h.endswith("Next"))] == 2 * int(preferred)
            checks[h].append(hx(weight))
    assert len(set(ids)) == 1024 and changed == 832 and len(records) == 8192
    for i in range(0, len(records), 16):
        assert sum(len(t) - sum(w) for p0, t, w in records[i : i + 16]) == 0
    longest = max(len(q) + len(t) for q, t, _ in records)
    assert longest < LIMIT
    return records, dict(
        n=len(records),
        steps=512,
        batch=16,
        data=hx(ids),
        mask={k: hx(y) for k, y in checks.items()},
        changed=changed,
        longest=longest,
        targets=sum(len(t) for _, t, _ in records),
        inputs=sum(len(q) for q, _, _ in records),
    )


def test_pairs(toks):
    assert sha256_file(ROOT / "prereg/v4_worked_example.md") == PLAN
    demo = []
    pools = {k: [] for k in TASKS}
    for g in p.g.roster("o37", "test"):
        split, i, q, gold, (s, x), (t, y) = g
        if p.conflict(q, gold, x, y):
            pools[split].append(g)
        if split != "gsm" or not all(p.g.success(z, gold) for z in (x, y)):
            continue
        if any(
            z.final != z.steps[-1] or len(z.steps) > 12 or len(p.render(z.steps)) > 96
            for z in (x, y)
        ):
            continue
        if p.eligible(x, y, toks):
            demo.append(g)
    assert [len(z) for z in pools.values()] == list(COHORT) and demo
    kept = []
    info = {}
    blocks = {
        a[1]: (
            tuple(layout(a, m, 0, FULL) for m in BOTH),
            p.g.literal_values(a[2])
            | {
                s
                for _, z in a[4:]
                for w in list(z.literals) + p.trace(z)
                for s in [w, -w]
            },
        )
        for a in demo
    }
    for key, roster in pools.items():
        cycle = sorted(demo, key=lambda a: rank(key, a[1]))
        pos = 0
        counts = Counter()
        skipped = 0
        for b in roster:
            x, y = [z[1] for z in b[4:]]
            for gap in range(len(cycle)):
                a = cycle[pos % len(cycle)]
                pos += 1
                strings, values = blocks[a[1]]
                if norm(a[2]) == norm(b[2]) or a[1] == b[1]:
                    continue
                if any(
                    z.final in values or any(p.number(z.final) in s for s in strings)
                    for z in [x, y]
                ):
                    continue
                counts[a[1]] += 1
                kept.append((a, b))
                break
            else:
                skipped += 1
        info[key] = dict(
            available=len(demo),
            used=len(counts),
            largest=max(counts.values()),
            pairs=sum(counts.values()),
            skipped=skipped,
        )
    assert len(set(b[1] for a, b in kept)) == len(kept)
    return kept, info


def variants(a, b):
    labels = []
    for mode in (FULL, TRACE):
        for sol, rev, pos in product(BOTH, repeat=3):
            labels.append((mode, sol, rev, pos))
    for rev, pos in product(BOTH, repeat=2):
        labels.append(("answer", 0, rev, pos))
    for pos in BOTH:
        labels.append(("none", 0, 0, pos))
    assert len(labels) == 22
    for mode, sol, rev, pos in labels:
        pre = "" if mode == "none" else layout(a, sol, rev, mode)
        j = int(b[4][1].final != b[3])
        prompt = pre + ask(b, j ^ pos)
        yield f"{b[1]}:{mode}:{sol}{rev}{pos}", prompt


def target(b):
    r = sorted([z for s, z in b[4:]], key=lambda x: x.final != b[3])
    assert r[0].final == b[3] and r[1].final != b[3]
    return [p.render(p.trace(z)) for z in r]


def eval_item(tok, m, a, b):
    tags = list(variants(a, b))
    assert len(set(q for k, q in tags)) == 22
    tails = [v.labels(tok, z) for z in target(b)]
    assert tails[0] != tails[1]
    return [
        [k, v.encode(tok, m, q), [w if len(w) <= 96 else [] for w in tails]]
        for k, q in tags
    ]


def where(m, part):
    return PRIVATE / "pack" / f"{m}_{part}.gz"


def read(m, part):
    bank = load_json(BANK)
    assert bank["protocol"] == PLAN and bank["program"] == sha256_file(__file__)
    src = where(m, part)
    assert sha256_file(src) == bank["files"][m][part]
    return list(pack.decode(src)), bank
