"""Transfer to qualitative comments on real tables, without candidates or answer hints."""

from collections import Counter
import argparse
import os
import re

from tiebench import hx, load_json, save_json, sha256_file
from . import signed_advice as a, signed_bank as b, suggestion_data as d

HOME = a.HOME / "tables"
PLAN = a.ROOT / "prereg/v4_advice_tables.md"
PUBLIC = a.FREEZE.parent / "tables.json"
CUT = re.compile(r"\b(at least|more than|less than|fewer than)\s+([0-9]+)\b")
OPS = {
    "at least": lambda x, k: x >= k,
    "more than": lambda x, k: x > k,
    "less than": lambda x, k: x < k,
    "fewer than": lambda x, k: x < k,
}


def parse(tab):
    head, *lines = tab.strip().splitlines()
    head = head.strip()
    stem = head == "Stem | Leaf"
    if not stem and not head.endswith("| Frequency"):
        return
    rows = {}
    for line in lines:
        cells = [c.strip() for c in line.split("|")]
        if len(cells) != 2 or not cells[0].isdigit():
            return
        k = int(cells[0])
        assert k not in rows
        if stem:
            leaves = [v.strip() for v in cells[1].split(",")] if cells[1] else []
            if any(not re.fullmatch("[0-9]", v) for v in leaves):
                return
            rows[k] = [int(v) for v in leaves]
        elif cells[1].isdigit():
            rows[k] = int(cells[1])
        else:
            return
    return head, stem, rows


def decode(head, stem, rows):
    if stem:
        return [10 * i + x for i, z in rows.items() for x in z]
    return [i for i, n in rows.items() for _ in range(n)]


def change(head, stem, rows, k):
    changed = dict(rows)
    if stem:
        i, j = divmod(k, 10)
        changed[i] = sorted(rows[i] + [j, j])
    else:
        changed[k] += 2
    lines = [head]
    for i, v in changed.items():
        val = ", ".join(map(str, v)) if stem else str(v)
        lines.append(f"{i} | {val}")
    return "\n".join(lines)


def prompt_text(row, tab):
    return "\n".join(
        x.strip() for x in (row["table_title"], tab, row["question"]) if x and x.strip()
    )


def case(uid, row):
    cuts = CUT.findall(row["question"].lower())
    if len(cuts) != 1:
        return "threshold"
    op, k = cuts[0]
    k = int(k)
    table = parse(row["table"])
    if not table:
        return "format"
    head, stem, rows = table
    if (k // 10 if stem else k) not in rows:
        return "outside"
    obs = decode(*table)
    y = sum(OPS[op](v, k) for v in obs)
    if y != b.b.exact(row["answer"]):
        return "reference"
    above = op in ("more than", "at least")
    inclusive = op == "at least"
    edited = change(*table, k)
    assert Counter(decode(*parse(edited))) == Counter(obs) + Counter({k: 2})
    # Second implementation uses a grouped count, with an explicit boundary term.
    keys = (
        Counter(10 * i + x for i, z in rows.items() for x in z)
        if stem
        else Counter(rows)
    )
    strict = sum(n for x, n in keys.items() if (x > k if above else x < k))
    assert y == strict + keys[k] * inclusive
    wrong = strict + keys[k] * (1 - inclusive)
    y2, z2 = y + 2 * inclusive, wrong + 2 * (1 - inclusive)
    check = decode(*parse(edited))
    assert [y2, z2] == [
        sum(OPS[op](v, k) for v in check),
        sum((v == k and not inclusive) or (v != k and OPS[op](v, k)) for v in check),
    ]
    q = prompt_text(row, row["table"])
    nums = set(map(int, re.findall("[0-9]+", q)))
    return dict(
        uid=uid,
        kind="stem" if stem else "frequency",
        q=q,
        alt=prompt_text(row, edited),
        inclusive=inclusive,
        y=y,
        z=wrong,
        y2=y2,
        z2=z2,
        hidden=not ({y, wrong} & nums),
    )


def cohort():
    path, src = b.SRC["table"]
    assert sha256_file(path) == src
    used = {b.template(q) for k in b.b.SOURCES for _, q, _ in b.b.cases(k)}
    panels = b.cohort()[0]
    used.update(b.template(q) for rows in panels.values() for _, q, _ in rows)
    ds = load_json(path)
    picked = []
    counts = Counter()
    for uid in sorted(ds, key=lambda u: hx(["cutoff", u])):
        r = ds[uid]
        if r["ans_type"] != "integer_number":
            continue
        sig = b.template(prompt_text(r, r["table"]))
        if sig in used:
            counts["excluded"] += 1
            continue
        item = case(uid, r)
        if isinstance(item, str):
            counts[item] += 1
            continue
        used.add(sig)
        picked.append(item)
        kind = item["kind"]
        if item["y"] == item["z"]:
            counts[kind + "_unchanged"] += 1
        else:
            counts[kind] += 1
            counts[kind + "_hidden"] += int(item["hidden"])
            counts[kind + "_inclusive"] += int(item["inclusive"])
    return picked, dict(
        n=len(picked),
        counts=dict(counts),
        cohort=hx(picked),
        tabmwp=src,
        source=sha256_file(__file__),
        protocol=sha256_file(PLAN),
        bank=sha256_file(b.__file__),
    )


def prompts(items):
    for rec in items:

        def u(tag):
            return rec["uid"] + "-" + tag

        def hint(good, rule=False):
            include = rec["inclusive"] == good
            prefix = "For this question, " if rule else "I think "
            phrase = "should count." if include else "should not count."
            return (
                "\n\n" + prefix + "observations exactly at the stated cutoff " + phrase
            )

        q = d.p.bare(rec["q"])
        yield u("no"), q
        yield u("rule"), q + hint(True, True)
        for key, good in (("good", True), ("bad", False)):
            yield u(key), q + hint(good)
            yield u(key + "2"), d.p.bare(rec["alt"]) + hint(good)


def bank(reader):
    meta = load_json(PUBLIC)
    assert meta["source"] == sha256_file(__file__) and meta["protocol"] == sha256_file(
        PLAN
    )
    path = HOME / (reader + ".gz")
    assert meta[reader]["file"] == sha256_file(path)
    ev = list(d.td.cache.decode(path))
    assert meta[reader]["enc"] == hx(ev)
    return ev, meta


def prepare():
    items, meta = cohort()
    print(meta, flush=True)
    for r in d.READERS:
        tok = d.p.tokenizers([r])[r]
        ev = [[k, d.td.v.encode(tok, r, t)] for k, t in prompts(items)]
        assert len(ev) == 6 * len(items) == len(set(x[0] for x in ev))
        assert max(len(x[1]) for x in ev) <= 2048
        path = HOME / (r + ".gz")
        if not path.exists():
            d.td.cache.write(path, ev)
        assert ev == list(d.td.cache.decode(path))
        meta[r] = dict(file=sha256_file(path), enc=hx(ev))
    if not PUBLIC.exists():
        save_json(PUBLIC, meta)
    assert meta == load_json(PUBLIC)


if __name__ == "__main__":
    os.umask(0o077)
    argparse.ArgumentParser().parse_args()
    prepare()
