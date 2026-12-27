"""Freeze the two-release negative-choice audit and anonymous scoring panel."""

from collections import Counter
from itertools import product
import gzip

import numpy as np

from tiebench import alternatives as alt, hx, load_json, save_json, sha256_file, versions
from . import ARCHIVE, ROOT
from . import uf_revision as v
from . import uf_join as origin
from . import uf_graph as graph
from . import hidden_preference as h

PROTOCOL = "64f71ed6cb64cf812fa6b055b66a69c83b3fcd86c7aa20f5368f806f0e6a1cec"
OLD = "oct24"
NEW = "current"
PANELS = ("train", "test")
SETS = (OLD, NEW)
CARD = v.PATH / "negative_panel.json"
MAP = v.HOME / "negative_groups.json"
DOC = v.HOME / "negative_docs.json"


def check():
    assert PROTOCOL == sha256_file(ROOT / "prereg/v4_negative_credit.md")
    v.read()
    g = graph.read()
    return dict(
        protocol=PROTOCOL,
        old=v.PIN,
        legacy=sha256_file(v.CARD),
        revised=h.E15,
        source=sha256_file(__file__),
        helper=sha256_file(alt.__file__),
        graphs=hx(g),
    )


def lines(tag):
    from orjson import loads

    checks = load_json(origin.CARD)
    for name in origin.FILES:
        if tag == OLD:
            path = v.locate(name + ".jsonl")
            assert sha256_file(path) == v.verify()["files"][path.name]["sha256"]
            open_file = open
        else:
            path = ARCHIVE / ".bench/ac1231" / (name + ".jsonl.gz")
            assert sha256_file(path) == checks["files"][name]
            open_file = gzip.open
        with open_file(path, "rb") as f:
            for line in f:
                x = loads(line)
                yield x["instruction"], x["completions"]


def originals(tag):
    data = {}
    for q, items in lines(tag):
        key = v.key(q)
        if key in data:
            data[key] = None
            continue
        data[key] = [
            (v.key(z["response"]), float(z["overall_score"]), z["model"], len(z["response"]))
            for z in items
        ]
    print(tag, "source prompts", len(data), flush=True)
    return data


def enrolled():
    bank = graph.read()
    z = np.load(graph.FILE, allow_pickle=False)
    idx = z["idx"].tolist()
    raw = [(i, k, *r) for i, k, r in zip(idx, z["keys"].tolist(), z["codes"].tolist(), strict=True)]
    assert hx(raw) == bank["data"] and len(set(idx)) == len(idx)
    history = load_json(graph.SOURCE)["history"]
    return {s: set(idx[i] for i in graph.archive_order(s, len(idx), history)) for s in h.SEEDS}


def build(data, raw, keep):
    unique = {}
    selected = {}
    members = {}
    for tag in SETS:
        membership = Counter(r[0] for part in PANELS for r in data[tag, part]["exact"])
        unique[tag] = {q for q, n in membership.items() if n == 1}
        for part in PANELS:
            rows = data[tag, part]["exact"]
            members[tag, part] = versions.index(rows)
            for i, r in enumerate(rows):
                if r[0] not in unique[tag]:
                    continue
                if tag == NEW and part == "train":
                    selected[r[0]] = [s for s, ix in keep.items() if i in ix]

    norm = {tag: {r[0] for r in data[tag, "train"]["normalized"]} for tag in SETS}
    norm_id = {}
    for z in data.values():
        for r, n in zip(z["exact"], z["normalized"], strict=True):
            norm_id[r[0]] = n[0]
    groups = {}

    def add(label, q, pairs, **meta):
        assert len(pairs) > 0
        assert all(a != b for a, b in pairs)
        groups.setdefault(label, []).append(
            dict(
                q=q,
                pairs=pairs,
                old=q in members[OLD, "train"],
                current=q in members[NEW, "train"],
                old_ws=norm_id[q] in norm[OLD],
                current_ws=norm_id[q] in norm[NEW],
                new_batches=selected.get(q, []),
                **meta,
            )
        )

    # Subsets are allowed to overlap. A question counts only once in any one panel.
    legacy = members[OLD, "train"]
    for row in data[NEW, "train"]["exact"]:
        if versions.role(row, legacy)["status"] == "reverse":
            q, b, a, y, x = row
            old = legacy[q][0]
            assert old[1:3] == (a, b)
            add(
                "reversal",
                q,
                [(a, b)],
                strict=bool(old[3] > old[4] and y > x),
                fix=bool(old[3] == 10 and x == 1),
            )
    assert len(groups["reversal"]) == 229 and sum(z["strict"] for z in groups["reversal"]) == 225
    for row in data[OLD, "test"]["exact"]:
        q, a, b, x, y = row
        if q in unique[OLD] and a != b:
            add("original", q, [(a, b)], strict=x > y, prior=q in members[NEW, "test"])
    paired = {}
    for tag, part in product(SETS, PANELS):
        legit = {}
        alternatives = []
        for row in data[tag, part]["exact"]:
            q = row[0]
            if q not in unique[tag]:
                continue
            why, r = alt.join(row, raw[tag].get(q))
            if why != "ok":
                continue
            legit[q] = r
            other = alt.alternatives(r)
            if other:
                alternatives.append((q, [(b, row[2]) for b in other]))
        paired[tag, part] = legit
        sample = sorted(alternatives)
        if part == "train":
            sample = sample[:3000]
        print(tag, part, "lower ties", len(alternatives), "sampling", len(sample), flush=True)
        for q, pairs in sample:
            add(f"lower_{tag}_{part}", q, pairs)
    for left, right in product(PANELS, repeat=2):
        name = f"exchange_{left}_{right}"
        groups[name] = []
        a, b = paired[OLD, left], paired[NEW, right]
        for q in sorted(set(a) & set(b)):
            if alt.exchange(a[q], b[q]):
                _, i, r = a[q]
                _, j, s = b[q]
                add(name, q, [(s[j][0], r[i][0])])
    return groups


def index_docs(groups):
    assert all(len(rows) == len({r["q"] for r in rows}) for rows in groups.values())
    items = sorted(
        {(r["q"], a) for rows in groups.values() for r in rows for p in r["pairs"] for a in p}
    )
    ix = {x: i for i, x in enumerate(items)}
    by_q = {q: i for i, q in enumerate(sorted({x[0] for x in items}))}

    def replace(r):
        q = r["q"]
        return dict(r, q=by_q[q], pairs=[[ix[q, a], ix[q, b]] for a, b in r["pairs"]])

    return items, {k: [replace(z) for z in rows] for k, rows in groups.items()}


def collect(items):
    idx = {z: i for i, z in enumerate(items)}
    needed = {x[0] for x in items}
    missing = set(items)
    docs = [{} for i in items]
    for tag in SETS:
        if not missing:
            break
        for q, options in lines(tag):
            key = v.key(q)
            if key not in needed:
                continue
            for r in options:
                a = r["response"]
                v0 = (key, v.key(a))
                if v0 in missing:
                    docs[idx[v0]] = dict(q=q, a=a)
                    missing.remove(v0)
    assert not missing, len(missing)
    assert [(v.key(r["q"]), v.key(r["a"])) for r in docs] == items
    return docs


def statistics(groups):
    out = {}
    for k, g in groups.items():
        seen = Counter()
        for x in g:
            seen["old_train"] += x["old"]
            seen["new_train"] += x["current"]
            seen["all_seeds"] += len(x["new_batches"]) == 3
            seen["strict"] += x.get("strict", False)
            seen["fix"] += x.get("fix", False)
            seen["new_test"] += x.get("prior", False)
            seen["comparisons"] += len(x["pairs"])
        out[k] = dict(n=len(g), **seen)
        print(k, out[k], flush=True)
    return out


def freeze():
    identity = check()
    used = enrolled()
    v.fetch()
    data = {(tag, part): v.load_file(tag, part) for tag, part in product(SETS, PANELS)}
    raw = {tag: originals(tag) for tag in SETS}
    summary = {}
    for (tag, part), rec in data.items():
        z = alt.comparison(rec["exact"], raw[tag])
        assert z["reasons"].get("not_first_max", 0) == z["reasons"].get("grade", 0) == 0
        summary[tag + "_" + part] = z
        print(
            tag,
            part,
            z["reasons"],
            {a: (round(x["tv_uniform"], 4), round(x["tie_pct"], 2)) for a, x in z["negative"].items()},
            flush=True,
        )
    groups0 = build(data, raw, used)
    del data, raw
    items, groups = index_docs(groups0)
    counts = statistics(groups)
    docs = collect(items)
    digest = save_json(DOC, docs, privacy_check=False, overwrite=True)
    mapping = save_json(MAP, groups, overwrite=True)
    card = dict(
        lock=identity,
        counts=counts,
        finite=summary,
        docs=digest,
        groups=mapping,
        documents=len(docs),
        unique_prompts=len({r["q"] for r in docs}),
    )
    if CARD.exists():
        assert load_json(CARD) == card
    else:
        print("freeze", save_json(CARD, card))


def read(answers=False):
    card = load_json(CARD)
    assert (
        card["lock"] == check()
        and card["groups"] == sha256_file(MAP)
        and card["docs"] == sha256_file(DOC)
    )
    return load_json(DOC if answers else MAP)


if __name__ == "__main__":
    freeze()
