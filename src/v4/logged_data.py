"""A single random display sampled before either correctness or teacher acceptance."""

from argparse import ArgumentParser
from collections import Counter
from tiebench import hx, load_json, save_json, sha256_file
from . import RUN, REPORT, ROOT, checked_sources as src, checked_data as d

PLAN = "4ac423f365e86b0e8fdc02ee2c4fec5c60b89dd04dc838d00f4b2b880bdc1da3"
HOME = RUN / "logged_teacher"
OUT = REPORT / "logged_teacher"
WRITERS = src.MODELS
STOCK = ("ms24", "phi14")
MODELS = WRITERS + STOCK
TRAINERS = ("forkF", "forkL")
SEEDS = (191001, 191002, 191003)
SIDES = ("Linked", "Independent")
STAMP = OUT / "inputs.json"
ARCHIVE = HOME / "proposals.gz"
KINDS = ("none", "single", "identical", "distinct")


def sign():
    assert sha256_file(ROOT / "prereg/v4_logged_teacher.md") == PLAN
    return dict(
        plan=PLAN,
        source=sha256_file(__file__),
        bank=d.versions(),
        registration=sha256_file(d.STAMP),
    )


def toss(s, i, stage):
    assert s in SEEDS and stage in ("teacher", "student")
    return int(hx(["one-unfiltered-order", stage, s, i]), 16) % 2


def roster():
    first = set()
    for m in WRITERS:
        z = d.cache.read(m, "train")[0]
        ids = {r[0] for r in z}
        assert len(ids) == 2048 and (not first or ids == first)
        first = ids
    qs = src.b.cases("train")
    prior = {d.CLEAN(q) for i, q, a in qs if i in first}
    tested = {d.CLEAN(q) for t in d.PRIMARY for i, q, a in src.b.cases(t)}
    for t in d.once.TASKS:
        tested.update(d.CLEAN(q) for q, _, _ in d.once.raw(t))
    seen = set()
    totals = Counter()
    solvers = [src.read(m) for m in ("o332", "q314")]
    rows = []
    for i, q, g in sorted(qs, key=lambda z: hx(["full-check-unique", z[0]])):
        totals["total"] += 1
        norm = d.CLEAN(q)
        if i in first or norm in prior:
            totals["prior"] += 1
            continue
        if norm in tested:
            totals["evaluation"] += 1
            continue
        if norm in seen:
            totals["duplicate"] += 1
            continue
        seen.add(norm)
        # All eligible questions stay in the population even with two failed proposals.
        (a, x), (b, y) = [r[i] for r in solvers]
        gold = d.p.number(g)
        pair = [
            d.p.render(k.steps) if d.valid(k) and k.final == g else None for k in (x, y)
        ]
        n = sum(z is not None for z in pair)
        assert all(z is None or z.splitlines()[-1] == gold for z in pair)
        group = n if n < 2 or pair[0] == pair[1] else 3
        totals["same_expression"] += int(a == b)
        totals["kind_" + KINDS[group]] += 1
        rows.append([i, q, a, b, pair, gold, group])
    stamp = load_json(d.STAMP)["summary"]["counts"]
    assert totals["total"] == stamp["pool"] and totals["prior"] == stamp["teacher"]
    assert totals["duplicate"] == stamp.get("repeat", 0) and totals[
        "evaluation"
    ] == stamp.get("test", 0)
    assert (
        len(rows)
        == stamp["singles_eligible"] + stamp["ties_eligible"] + stamp["neither"]
    )
    return rows, dict(totals)


def encoded(m, rows):
    tok = src.tokenizer(m)
    views = []
    out = set()
    for i, q, a, b, _, _, _ in rows:
        x = [
            d.p.v.encode(tok, m, d.p.display(q, u, v, "choose"))
            for u, v in ((a, b), (b, a))
        ]
        if not all(0 < len(y) <= 1952 for y in x):
            out.add(i)
        views.append([i, x])
    return views, out


def prepare(verify):
    record = sign()
    all_rows, tallies = roster()
    labels = {}
    removed = set()
    for m in MODELS:
        labels[m], bad = encoded(m, all_rows)
        removed.update(bad)
    rows = [r for r in all_rows if r[0] not in removed]
    assert len(rows) == len(set(r[0] for r in rows)) and len(rows) > 5000
    assert all(i not in removed for i, *_ in rows)
    keys = [i for i, *_ in rows]
    pin = {}
    for m in MODELS:
        kept = [x for x in labels[m] if x[0] not in removed]
        assert [i for i, _ in kept] == keys
        file = HOME / "views" / (m + ".gz")
        if not verify and not file.exists():
            d.cache.write(file, kept)
        assert list(d.cache.decode(file)) == kept
        pin[m] = dict(
            views=hx(kept),
            file=sha256_file(file),
            max_tokens=max(len(t) for _, v in kept for t in v),
        )
    if not verify and not ARCHIVE.exists():
        d.cache.write(ARCHIVE, rows)
    assert list(d.cache.decode(ARCHIVE)) == rows
    order = {
        str(s): {k: hx([toss(s, i, k) for i in keys]) for k in ("teacher", "student")}
        for s in SEEDS
    }
    rec = dict(
        pin=record,
        tallies=tallies,
        skipped=len(removed),
        n=len(rows),
        keys=hx(keys),
        views=pin,
        file=sha256_file(ARCHIVE),
        rows=hx(rows),
        order=order,
    )
    if not verify and not STAMP.exists():
        save_json(STAMP, rec)
    assert load_json(STAMP) == rec
    print(rec["n"], rec["skipped"], tallies, hx(rec))


def read(m, s):
    rec = load_json(STAMP)
    assert m in MODELS and rec["pin"] == sign() and s in SEEDS
    path = HOME / "views" / (m + ".gz")
    assert rec["views"][m]["file"] == sha256_file(path) and rec["file"] == sha256_file(
        ARCHIVE
    )
    rows = list(d.cache.decode(ARCHIVE))
    data = list(d.cache.decode(path))
    assert rec["views"][m]["views"] == hx(data) and rec["rows"] == hx(rows)
    ids = [k for k, _ in data]
    assert hx(ids) == rec["keys"] == hx([z[0] for z in rows]) and len(rows) == rec["n"]
    coins = {}
    for role in ("teacher", "student"):
        coins[role] = [toss(s, i, role) for i in ids]
        assert hx(coins[role]) == rec["order"][str(s)][role]
    shown = [[i, v[j]] for (i, v), j in zip(data, coins["teacher"], strict=True)]
    return rows, data, shown, coins


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    prepare(**vars(parser.parse_args()))
