"""One call per problem at each transition. No filter sees both histories."""

import sys
from argparse import ArgumentParser
from collections import Counter
from time import monotonic

from tiebench import load_json, save_json, hx, sha256_file
from . import (
    ROOT,
    RUN,
    REPORT,
    checked_bank as bank,
    checked_data as d,
    checked_sources as src,
    judge_letters as j,
    logged_bank as linked,
    mode_engine,
    math_generate,
    explain_label as io,
    practice_data as extra,
)

PLAN = "49e549e1b23b1a4ee121ec7390388ed93c4271bedd0fc983d0f9279e70a09921"
OUT = REPORT / "single_chain"
HOME = RUN / "single_chain"
SEEDS = (199001, 199002, 199003)
HISTORIES = ("AB", "BA")
SIDES = ("Linked", "Independent")
FIRST = "Middle"
WEIGHTED = True


def sign():
    assert sha256_file(ROOT / "prereg/v4_single_chain.md") == PLAN
    return dict(
        design=sha256_file(__file__),
        protocol=PLAN,
        code={
            mod.__name__: sha256_file(mod.__file__)
            for mod in (
                j,
                j.ck,
                j.c,
                j.p,
                bank,
                linked,
                d,
                src,
                mode_engine,
                math_generate,
                io,
                extra,
            )
        },
    )


def coin(stage, s, i):
    return int(hx(["single-chain", stage, s, i]), 16) % 2


def initial(m):
    """Exclude evaluation and second-round problems before looking up any decisions."""
    tr, _, _, choices, _ = j.data("ms24", m)
    srcs = {row[0]: row[1] for row in j.p.d.original()}
    future = list(d.cache.decode(d.TEACH))
    omit = {z[0] for z in future}
    avoid = {d.CLEAN(z[1]) for z in future}
    assert len(omit) == len(avoid) == 1804
    tests = {d.CLEAN(q) for t in d.PRIMARY for _, q, _ in src.b.cases(t)}
    for t in d.once.TASKS:
        tests.update(d.CLEAN(q) for q, _, _ in d.once.raw(t))
    prior = set()
    good = []
    exclusions = Counter()
    for i, x, y, _ in sorted(tr, key=lambda z: hx(["initial-letters", z[0]])):
        q = d.CLEAN(srcs[i])
        if i in omit or q in avoid:
            exclusions["later"] += 1
        elif q in tests or q in prior:
            exclusions["other"] += 1
        else:
            good.append((i, x, y))
        prior.add(q)
    trim = len(good) % 16
    exclusions["trim"] = trim
    assert len(good) + sum(exclusions.values()) - trim == 5088
    return good[: len(good) - trim], choices, dict(exclusions)


def key(m, s, a, view):
    assert s in SEEDS and m in src.MODELS and a in HISTORIES and view in (FIRST, *SIDES)
    return f"{m}_{s}_{a}_{view}"


def paths(m, s, a, z):
    name = key(m, s, a, FIRST if z == FIRST else "Linked").replace("_Linked", "_Last")
    return HOME / "bank" / (name + ".gz"), OUT / "bank" / (name + ".json")


def targets(m, s, z):
    if z == FIRST:
        rows, views, _, _ = d.read(m)
        give = [views[2 * j + coin("teacher", s, r[0])] for j, r in enumerate(rows)]
        assert len(give) == len(set(i for i, v in give)) == 1804
        return give, {}
    child = bank.other(m)
    _, _, ev, marks = d.read(child)
    return extra.evaluation(child, ev, marks)


def record(m, s, a, z, blocks, stats, source, evals, verify):
    raw, meta = paths(m, s, a, z)
    seed = s if z == FIRST else s + 1000
    assert len(blocks) % 16 == 0 and len(set(r[0] for r in blocks)) == len(blocks)
    assert all(y and max(map(len, x)) + len(y) <= 2048 for i, x, y in blocks)
    assert max(len(x) for i, x in evals) <= 2048
    plans = {u: linked.schedule(blocks, seed, u)[1] for u in SIDES}
    assert all(
        plans[SIDES[0]][k] == plans[SIDES[1]][k]
        for k in plans["Linked"]
        if k != "views"
    )
    if not verify and not raw.exists():
        d.cache.write(raw, [blocks])
    assert list(d.cache.decode(raw)) == [blocks]
    doc = dict(
        pin=sign(),
        middle=m,
        seed=seed,
        history=a,
        stage=z,
        source=source,
        evaluation=hx(evals),
        kept=len(blocks),
        eligible=len(blocks) >= 128,
        roster=hx([i for i, x, y in blocks]),
        stats=stats,
        plan=plans,
        raw=sha256_file(raw),
        content=hx(blocks),
    )
    if not verify and not meta.exists():
        save_json(meta, doc)
    assert load_json(meta) == doc
    print(meta.stem, len(blocks), stats, flush=True)


def prepare(m, verify):
    group, choices, counts = initial(m)
    for s in SEEDS:
        prompts, _ = targets(m, s, FIRST)
        for a in HISTORIES:
            blocks = []
            stats = Counter(counts)
            for i, x, y in group:
                show = coin("judge", s, i)
                assert len(x) == len(y) == 2
                if j.p.depends(y):
                    chosen = choices[a][i][show]
                    stats["ties"] += 1
                    stats["chosen_first"] += int(chosen == show)
                else:
                    chosen = int(not y[0])
                    stats["identical" if all(y) else "single"] += 1
                assert y[chosen] and (
                    chosen == j.p.solution(y, choices[a].get(i))[show]
                )
                blocks.append([i, [x[show], x[show]], y[chosen]])
            assert len(blocks) == stats["identical"] + stats["single"] + stats["ties"]
            record(
                m,
                s,
                a,
                FIRST,
                blocks,
                dict(stats),
                sha256_file(j.receipt("ms24", m)),
                prompts,
                verify,
            )


def station(m, s, a, z):
    name = key(m, s, a, z)
    _, meta = paths(m, s, a, z)
    receipt = load_json(meta)
    first = z == FIRST
    seed = s if first else s + 1000
    assert receipt["pin"] == sign() and receipt["eligible"] and receipt["seed"] == seed
    assert receipt["middle"] == m and receipt["history"] == a
    cfg = dict(
        middle=m,
        pair=s,
        seed=seed,
        history=a,
        side=z,
        reader=m if first else bank.other(m),
        protocol=PLAN,
        bank=sha256_file(meta),
        evaluation=receipt["evaluation"],
        contract=receipt["plan"]["Linked" if first else z],
        batch=96,
        budget=20000,
        limit=2048,
        cap=96,
        probe=False,
    )
    return HOME / "fits" / name, cfg


def training(cfg, tok):
    z = cfg["side"]
    raw, meta = paths(cfg["middle"], cfg["pair"], cfg["history"], z)
    ref = load_json(meta)
    assert sha256_file(meta) == cfg["bank"] and sha256_file(raw) == ref["raw"]
    (blocks,) = d.cache.decode(raw)
    assert hx(blocks) == ref["content"]
    work, plan = linked.schedule(blocks, cfg["seed"], "Linked" if z == FIRST else z)
    assert plan == cfg["contract"]
    return work, plan


def outputs(m, s, a, z):
    root, cfg = station(m, s, a, z)
    doc, raw = io.collect(root, cfg)
    views, marks = targets(m, s, z)
    assert (
        hx(views) == cfg["evaluation"]
        and doc["training"]["contract"] == training(cfg, None)[1]
    )
    assert doc["training"]["initial"] != doc["training"]["final"]
    for (i, v), r in zip(views, raw, strict=True):
        assert r["id"] == i and len(v) == r["n_in"]
    return root, cfg, doc, raw, marks


def filter_one(m, s, a, verify):
    """Exactly one answer for this seed, problem and history is available here."""
    root, cfg, doc, raw, _ = outputs(m, s, a, FIRST)
    rows, views, _, _ = d.read(m)
    child = bank.other(m)
    again, encoded, _, _ = d.read(child)
    assert again == rows
    tok = src.tokenizer(child)
    (first_rows,) = d.cache.decode(paths(m, s, a, FIRST)[0])
    assert set(r[0] for r in rows).isdisjoint(r[0] for r in first_rows)
    stats = Counter()
    accepted = []
    for n, (row, ans) in enumerate(zip(rows, raw, strict=True)):
        i, q, u, v, valid, gold, _ = row
        show, redraw = coin("teacher", s, i), coin("fresh", s, i)
        assert ans["id"] == views[2 * n + show][0] == i + "_" + str(show)
        kind = "tie" if all(t is not None for t in valid) else "single"
        assert valid[0] != valid[1]
        stats[kind + "_asked"] += 1
        reply = bank.exact(ans, valid, gold)
        if reply is None:
            continue
        stats[kind + "_passed"] += 1
        pos = valid.index(reply)
        prompts = [encoded[2 * n + k][1] for k in (show, redraw)]
        assert all(encoded[2 * n + k][0] == i + "_" + str(k) for k in (0, 1))
        y = d.p.v.labels(tok, reply)
        assert tok.decode(y[:-1]) == reply and reply.splitlines()[-1] == gold
        accepted.append(([i, prompts, y], kind, pos, show, redraw))
    assert stats["tie_asked"] == 1036 and stats["single_asked"] == 768
    accepted.sort(key=lambda z: hx(["single-chain-trim", s, z[0][0]]))
    stats["trim"] = len(accepted) % 16
    blocks = []
    for block, kind, pos, show, redraw in accepted[: len(accepted) - stats["trim"]]:
        blocks.append(block)
        stats[kind + "_used"] += 1
        stats[kind + "_first"] += int(show == pos)
        stats[kind + "_fresh_first"] += int(redraw == pos)
    source = dict(
        job=doc["job"], receipts=sha256_file(root / "complete.json"), file=doc["file"]
    )
    record(
        m, s, a, "Last", blocks, dict(stats), source, targets(m, s, "Linked")[0], verify
    )


def run(m, s, a, z):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    start = monotonic()
    root, cfg = station(m, s, a, z)
    if (root / "complete.json").exists():
        io.collect(root, cfg)
        return
    views, _ = targets(m, s, z)
    assert hx(views) == cfg["evaluation"]
    model, tok = math_generate.load_model(cfg["reader"])
    model, proof = mode_engine.fit(model, tok, cfg, sys.modules[__name__])
    assert proof["contract"] == cfg["contract"]
    io.deliver(start, root, cfg, model, tok, views, proof)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=["prepare", "run", "filter"])
    p.add_argument("m", choices=src.MODELS)
    p.add_argument("s", type=int, nargs="?", choices=SEEDS)
    p.add_argument("a", nargs="?", choices=HISTORIES)
    p.add_argument("z", nargs="?", choices=(FIRST, *SIDES))
    p.add_argument("--verify", action="store_true")
    x = p.parse_args()
    if x.action == "prepare":
        prepare(x.m, x.verify)
    elif x.action == "filter":
        filter_one(x.m, x.s, x.a, x.verify)
    else:
        run(x.m, x.s, x.a, x.z)
