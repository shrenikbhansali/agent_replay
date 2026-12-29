"""Two transitions with exactly matched sets of verified teaching replies."""

from argparse import ArgumentParser
from collections import Counter
from time import monotonic
import sys
from tiebench import load_json, save_json, sha256_file, hx
from . import (
    ROOT,
    REPORT,
    RUN,
    judge_letters as j,
    checked_bank as bank,
    checked_data as d,
    checked_sources as src,
    practice_data as extra,
    practice_fit,
    mode_engine,
    explain_label as io,
    math_generate,
)

PLAN = "707e870dad5d73c7165050ce15a288e46a9ced30031d2aea06a7da5447e184d4"
OUT = REPORT / "two_generations"
LOCAL = RUN / "two_generations"
FIRST = ("AB", "BA")
LAST = FIRST + ("Draw",)
MODELS = src.MODELS
SEEDS = (193001, 193002, 193003)
GEN = ("middle", "last")
WEIGHTED = True


def pin(m):
    assert m in MODELS and sha256_file(ROOT / "prereg/v4_two_generations.md") == PLAN
    return dict(
        plan=PLAN,
        implementation=sha256_file(__file__),
        judge=j.source("ms24", m),
        assignment=sha256_file(j.receipt("ms24", m)),
        lessons=bank.pin(),
        engine=practice_fit.verify(),
        dependencies=[
            sha256_file(x.__file__)
            for x in (
                j,
                j.p,
                j.c,
                j.ck,
                bank,
                extra,
                d,
                src,
                mode_engine,
                io,
                math_generate,
            )
        ],
    )


def name(m, g, s):
    assert m in MODELS and g in GEN and s in SEEDS
    return m + "_" + (str(s) if g == "last" else g)


def files(m, g, s):
    k = name(m, g, s)
    return LOCAL / "bank" / (k + ".gz"), OUT / "bank" / (k + ".json")


def routes(m, g):
    return m if g == "middle" else bank.other(m)


def arms(g):
    return FIRST if g == "middle" else LAST


def step(blocks, g, s, a):
    assert a in arms(g)
    key = src.ARMS[LAST.index(a)]
    if g == "middle":
        return extra.schedule(blocks, s, "Visible" + key)
    return bank.schedule(blocks, s + 1000, key)


def record(m, g, s, blocks, labels, counters, origins, roster, verify=False):
    child = routes(m, g)
    _, teach, ev, mark = d.read(child)
    views, gold = extra.evaluation(child, ev, mark)
    if g == "middle":
        views = teach + views
    assert len(dict(views)) == len(views) and max(len(v) for i, v in views) <= 2048
    schedules = {}
    for i, q, answers, *_ in blocks:
        assert len(q) == 2 and len(answers) == len(arms(g))
        assert all(sorted(p) == sorted(answers[0]) and len(p) == 2 for p in answers)
    assert len(blocks) % 8 == 0 and len({x[0] for x in blocks}) == len(blocks)
    assert [x[0] for x in blocks] == roster
    for seed in SEEDS if g == "middle" else [s]:
        group = {}
        for a in arms(g):
            rows, spec = step(blocks, g, seed, a)
            width = spec.get("width", 16)
            assert len(rows) == spec["steps"] * width and spec["steps"] * 8 == 2 * len(
                blocks
            )
            assert all(
                len(u) + len(v) <= 2048 and w == [1] * len(v) for u, v, w in rows
            )
            spec["step_bags"] = hx(
                [
                    sorted(y for q, y, w in rows[k : k + width])
                    for k in range(0, len(rows), width)
                ]
            )
            group[a] = spec
        for k in group["AB"]:
            if k != "label_order":
                assert len({doc[k] for doc in group.values()}) == 1
        schedules[str(seed)] = group
    folder, receipt = files(m, g, s)
    arrays = [blocks, labels, views, gold]
    if not verify and not folder.exists():
        d.cache.write(folder, arrays)
    assert list(d.cache.decode(folder)) == arrays
    meta = dict(
        audit=pin(m),
        middle=m,
        level=g,
        reader=child,
        previous=origins,
        roster=hx(roster),
        counts=counters,
        rows=len(blocks),
        eligible=len(blocks) >= 64,
        bank=sha256_file(folder),
        arrays=[hx(w) for w in arrays],
        schedules=schedules,
    )
    if not verify and not receipt.exists():
        save_json(receipt, meta)
    assert load_json(receipt) == meta
    print(m, g, s, len(blocks), counters, flush=True)


def group(i, options, mix):
    if not all(options):
        return "single"
    if options[0] == options[1]:
        return "identical"
    a, b = [mix[z][i] for z in FIRST]
    if a == b:
        return "fixed"
    if sum(a) != sum(b):
        return "open"
    return "switch" if a == [0, 1] else "inverse"


def middle(m, verify=False):
    tr, _, rec, mix, assignment = j.data("ms24", m)
    srcs = {w[0]: w[1:] for w in j.p.d.original()}
    assert len(srcs) == len(tr) == 5088
    future = list(d.cache.decode(d.TEACH))
    omit = {z[0] for z in future}
    avoid = {d.CLEAN(z[1]) for z in future}
    assert len(omit) == len(avoid) == 1804
    tests = {d.CLEAN(q) for t in d.PRIMARY for _, q, _ in src.b.cases(t)}
    for t in d.once.TASKS:
        tests.update(d.CLEAN(q) for q, _, _ in d.once.raw(t))
    spec = Counter()
    labels = []
    pool = []
    tok = src.tokenizer(m)
    p = d.p
    prior = set()
    counts = Counter()
    for i, views, ys, _ in sorted(tr, key=lambda z: hx(["initial-letters", z[0]])):
        q, g, u, v, x, y = srcs[i]
        norm = d.CLEAN(q)
        k = group(i, ys, mix)
        if i not in omit:
            spec[k] += 1
        reason = (
            "later"
            if i in omit or norm in avoid
            else "test"
            if norm in tests
            else "repeat"
            if norm in prior
            else k
        )
        prior.add(norm)
        counts[reason] += 1
        if reason not in ("single", "fixed", "switch", "inverse"):
            continue
        use = [j.p.solution(ys, mix[a].get(i)) for a in FIRST]
        assert sorted(use[0]) == sorted(use[1])
        text = [p.render(p.trace(z)) if z.final == g else None for z in (x, y)]
        answer = p.number(g)
        assert ys == [p.v.labels(tok, h) if h else [] for h in text]
        assert all(not t or t.splitlines()[-1] == answer for t in text)
        assert views == [
            p.v.encode(tok, m, p.display(q, a, b, "choose"))
            for a, b in ((u, v), (v, u))
        ]
        short = [
            p.v.encode(tok, m, p.display(q, a, b, "only")) for a, b in ((u, v), (v, u))
        ]
        target = p.v.labels(tok, answer)
        assert tok.decode(target[:-1]) == answer
        replies = [[ys[z] for z in w] for w in use]
        assert all(u for h in replies for u in h)
        assert (replies[0] != replies[1]) == (k in ("switch", "inverse"))
        # The unused bare-prompt field stays empty in this schedule.
        pool.append([i, views, replies, [], short, target])
        labels.append([k, *use[0], *use[1]])
    assert spec == Counter(single=1023, identical=1817, switch=514, open=426, fixed=129)
    assert sum(counts.values()) == 5088
    n = len(pool) // 8 * 8
    counts["trim"] = len(pool) - n
    for z in labels[:n]:
        counts["kept_" + z[0]] += 1
    record(
        m,
        "middle",
        SEEDS[0],
        pool[:n],
        labels[:n],
        dict(counts),
        dict(source=hx(rec), decisions=hx(mix), assignment=assignment),
        [z[0] for z in pool[:n]],
        verify,
    )


def station(m, g, s, a):
    assert a in arms(g)
    file, proof = files(m, g, s)
    doc = load_json(proof)
    assert doc["audit"] == pin(m) and doc["eligible"]
    assert doc["bank"] == sha256_file(file)
    assert doc["middle"] == m and doc["level"] == g and doc["reader"] == routes(m, g)
    cfg = dict(
        middle=m,
        reader=doc["reader"],
        level=g,
        arm=a,
        pair=s,
        seed=s + 1000 * (g == "last"),
        protocol=PLAN,
        program=sha256_file(__file__),
        bank=sha256_file(proof),
        evaluation=doc["arrays"][2],
        contract=doc["schedules"][str(s)][a],
        batch=96,
        budget=20000,
        limit=2048,
        cap=96,
        probe=False,
    )
    return LOCAL / "fits" / f"{m}_{g}_{a}_{s}", cfg


def read(cfg):
    file, proof = files(cfg["middle"], cfg["level"], cfg["pair"])
    ref = load_json(proof)
    assert ref["bank"] == sha256_file(file) and cfg["bank"] == sha256_file(proof)
    arrays = list(d.cache.decode(file))
    assert ref["arrays"] == [hx(v) for v in arrays]
    return arrays


def training(cfg, tok):
    blocks, *_ = read(cfg)
    rows, spec = step(blocks, cfg["level"], cfg["pair"], cfg["arm"])
    width = spec.get("width", 16)
    spec["step_bags"] = hx(
        [
            sorted(y for q, y, w in rows[k : k + width])
            for k in range(0, len(rows), width)
        ]
    )
    assert spec == cfg["contract"]
    return rows, spec


def run(m, g, s, a):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    root, cfg = station(m, g, s, a)
    if (root / "complete.json").exists():
        io.collect(root, cfg)
        return
    _, _, evals, _ = read(cfg)
    assert hx(evals) == cfg["evaluation"]
    model, tok = math_generate.load_model(cfg["reader"])
    trainer = practice_fit.expanded if g == "middle" else mode_engine.fit
    model, proof = trainer(model, tok, cfg, sys.modules[__name__])
    assert proof["contract"] == cfg["contract"]
    io.deliver(start, root, cfg, model, tok, evals, proof)


def outputs(m, g, s, a):
    root, cfg = station(m, g, s, a)
    _, _, views, marks = read(cfg)
    doc, raw = io.collect(root, cfg)
    stat = doc["training"]
    assert stat["initial"] != stat["final"] and stat["contract"] == cfg["contract"]
    assert hx(views) == cfg["evaluation"]
    for (id, v), ans in zip(views, raw, strict=True):
        assert ans["id"] == id and ans["n_in"] == len(v)
    return root, cfg, doc, raw, marks


def last(m, s, verify=False):
    rows, views, _, _ = d.read(m)
    sources = {}
    records = []
    initials = set()
    for a in FIRST:
        root, cfg, doc, raw, _ = outputs(m, "middle", s, a)
        assert len(raw) == len(views) + 8716
        assert [x["id"] for x in raw[: len(views)]] == [i for i, v in views]
        records.append(raw[: len(views)])
        sources[a] = dict(
            job=doc["job"],
            receipt=sha256_file(root / "complete.json"),
            outputs=doc["file"],
        )
        initials.add(doc["training"]["initial"])
    assert len(initials) == 1
    chosen, labels, counters = bank.selection(rows, records)
    blocks = bank.encode(m, s + 1000, rows, chosen)
    assert set(i[0] for i in blocks).isdisjoint(
        t[0] for t in next(d.cache.decode(files(m, "middle", s)[0]))
    )
    assert sum(x[-1] for x in labels) == len(chosen) == len(blocks)
    record(
        m,
        "last",
        s,
        blocks,
        labels,
        counters,
        sources,
        [i for i, j, ab in chosen],
        verify,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=["middle", "last", "run"])
    parser.add_argument("m", choices=MODELS)
    parser.add_argument("s", type=int, choices=SEEDS, nargs="?", default=SEEDS[0])
    parser.add_argument("g", choices=GEN, nargs="?")
    parser.add_argument("a", choices=LAST, nargs="?")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.mode == "middle":
        middle(args.m, args.verify)
    elif args.mode == "last":
        last(args.m, args.s, args.verify)
    else:
        run(args.m, args.g, args.s, args.a)
