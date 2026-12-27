"""Collect the 17 by 17 comparison graphs. No model scores or evaluation text."""

import gzip
import hashlib
import random
from collections import Counter
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from . import ROOT, NEW, REPORT, ARCHIVE
from . import uf_design as d
from . import hidden_preference as h

PLAN = "780fbf14ac077da34adbf631f9dfdf871e8cf420e32ba9e423da34d2e1d383f5"
CARD = REPORT / "hidden/graphs.json"
FILE = NEW / "hidden/graphs.npz"
SOURCE = REPORT / "hidden_preference.json"


def check():
    d.verify()
    assert sha256_file(ROOT / "prereg/v4_credit_flow.md") == PLAN
    assert load_json(SOURCE)["source"] == h.E15


def raw_index():
    """Build a mapping from the exact original data, collapsing no text variants."""
    from orjson import loads

    audit = load_json(d.origin.CARD)
    assert sha256_file(d.train.TRAIN) == audit["train"]
    lookup = {}
    for stem in d.origin.FILES:
        p = ARCHIVE / ".bench/ac1231" / (stem + ".jsonl.gz")
        assert sha256_file(p) == audit["files"][stem]
        with gzip.open(p, "rb") as f:
            for line in f:
                z = loads(line)
                key = hx(z["instruction"])
                if key in lookup:
                    lookup[key] = None
                else:
                    lookup[key] = [
                        (hx(y["response"]), y["model"], float(y["overall_score"]))
                        for y in z["completions"]
                    ]
    return lookup


def enroll():
    lookup = raw_index()
    known = d.train.read()
    roster = sorted(d.origin.exposure())
    assert len(roster) == 17
    reasons = Counter()
    record = []
    for i, pid, q, a, b, left, right, tie in d.train.rows():
        key = hx(d.train.ordered_key(pid, a, b, tie))
        ix = len(record)
        record.append((i, key, int(tie), -1, -1))
        exact = lookup.get(hx(q))
        group = "ties" if tie else "strict"
        if not exact:
            reasons[group + "_question"] += 1
            continue
        if d.banks.norm(a) == d.banks.norm(b):
            reasons[group + "_identical"] += 1
            continue
        ha, hb = hx(a), hx(b)
        aa = [y for y in exact if y[0] == ha]
        bb = [y for y in exact if y[0] == hb]
        if len(aa) != 1 or len(bb) != 1:
            reasons[group + "_ambiguous"] += 1
            continue
        if left != aa[0][2] or right != bb[0][2]:
            reasons[group + "_score"] += 1
            continue
        f, l = aa[0][1], bb[0][1]
        if f == l:
            reasons[group + "_self"] += 1
            continue
        if tie:
            assert known[i]["models"] == [f, l] and known[i]["unique"] and not known[i]["discrepancy"]
        record[ix] = (i, key, int(tie), roster.index(f), roster.index(l))
        reasons[group + "_count"] += 1
    assert len(record) == 61038 and reasons["ties_count"] == 7185
    assert sum(reasons.values()) == len(record)
    return roster, record, dict(reasons)


def counts(rows, size):
    """Directed win-count matrices on strict pairs, then on ties, before reversal."""
    z = np.zeros((2, size, size), int)
    for _, _, tie, a, b in rows:
        if a == -1:
            assert b == -1
            continue
        assert 0 <= b < size and 0 <= a < size and a != b and tie in [0, 1]
        z[tie, a, b] += 1
    return z


def archive_order(seed, length, history):
    ids = list(range(length))
    random.Random(seed).shuffle(ids)
    ids = ids[: (length // 32) * 32]
    key = ",".join(map(str, ids)) + ":" + str(len(ids))
    assert hashlib.sha256(key.encode()).hexdigest() == history[str(seed)]["pair_order_digest"]
    return ids


def signed_bank(bank, domain, order, sign, lookup, roster):
    assert len(order) == len(sign) == len(bank)
    for j in order:
        z = bank[j]
        i, key, tie, a, b = lookup[z["id"]]
        assert key == z["key"] and int(z["tie"]) == tie
        if z["sources"] is not None:
            assert a >= 0 and [roster[a], roster[b]] == z["sources"]
        if domain == "bridge":
            assert a >= 0 and (roster[a] not in d.G or roster[b] not in d.G)
        assert sign[j] == 1 or (sign[j] == -1 and tie)
        if sign[j] == -1:
            a, b = b, a
        yield (i, key, tie, a, b)


def aggregate(roster, record):
    lookup = {r[0]: r for r in record}
    assert len(lookup) == len(record)
    history = load_json(SOURCE)["history"]
    size = len(roster)
    graphs = {}
    for seed in h.SEEDS:
        ids = archive_order(seed, len(record), history)
        c = counts((record[j] for j in ids), size)
        graphs["archive_" + str(seed)] = c.tolist()
    for domain, rules in (("natural", [0]), ("bridge", range(1, 11))):
        bank = d.read(domain)
        for r in rules:
            order, sign = d.assignment(bank, domain, r, 1, d.SEEDS[0])
            c = counts(signed_bank(bank, domain, order, sign, lookup, roster), size)
            order, sign = d.assignment(bank, domain, r, -1, d.SEEDS[0])
            c0 = counts(signed_bank(bank, domain, order, sign, lookup, roster), size)
            assert np.array_equal(c0[0], c[0]) and np.array_equal(c0[1], c[1].T)
            if domain == "bridge":
                v = c[1].sum(1) - c[1].sum(0)
                target = {k: 256 * p for k, p in zip(d.G, d.CUTS[r - 1], strict=True)}
                assert v.tolist() == [target.get(g, 0) for g in roster]
                assert [int(z.sum()) for z in c] == [14336, 2048]
            graphs[domain + "_" + str(r)] = c.tolist()
    return graphs


def run():
    check()
    roster, record, reasons = enroll()
    print(reasons, flush=True)
    graphs = aggregate(roster, record)
    z = counts(record, len(roster))
    old = load_json(d.train.CARD)
    assert [old["chosen"].get(k, 0) for k in roster] == z[1].sum(1).tolist()
    assert [old["rejected"].get(k, 0) for k in roster] == z[1].sum(0).tolist()
    obj = dict(
        protocol=PLAN,
        source=sha256_file(__file__),
        history=sha256_file(SOURCE),
        assignment=sha256_file(d.LOCK),
        data=hx(record),
        roster=roster,
        reasons=reasons,
        full=z.tolist(),
        graphs=graphs,
    )
    if CARD.exists():
        assert load_json(CARD) == obj
    else:
        print("lock", save_json(CARD, obj), flush=True)
    FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FILE,
        idx=np.array([x[0] for x in record]),
        keys=np.array([x[1] for x in record]),
        codes=np.array([x[2:] for x in record], int),
    )
    print("Natural counts", np.array(graphs["natural_0"]).sum((1, 2)), flush=True)


def read():
    check()
    z = load_json(CARD)
    assert z["protocol"] == PLAN and z["source"] == sha256_file(__file__)
    assert z["history"] == sha256_file(SOURCE)
    assert z["assignment"] == sha256_file(d.LOCK)
    return z


if __name__ == "__main__":
    run()
