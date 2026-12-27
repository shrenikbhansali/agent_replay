"""Freeze natural and held-pair-out credit assignments before model scoring."""

from collections import Counter
from itertools import combinations
import gzip
import numpy as np

from tiebench import hx, load_json, sha256_file, save_json
from . import ARCHIVE, NEW, REPORT, ROOT
from . import uf_training as train
from . import uf_join as origin
from . import uf_external_data as banks
from . import hidden_preference as h
from . import uf_score as us

PLAN = "e895206d4a46c313497fde3a9c7c78a421a00a4c06f676ff618084c4c4495439"
SOURCE = "ca15f39c2713fdb3a3802bbeec9995066a6a38e3303dd2117069f7e344b72b61"
CACHE = NEW / "hidden/order_enrollment.json"
LOCK = REPORT / "order/enrollment.json"
SEEDS = (143101, 143102, 143103)
COUNT = 16384
MODELS = ("qwen3", "o37")
G = (
    "gpt-3.5-turbo",
    "gpt-4",
    "llama-2-13b-chat",
    "llama-2-70b-chat",
    "llama-2-7b-chat",
    "vicuna-33b",
    "wizardlm-13b",
    "wizardlm-70b",
)
TASKS = ("ties", "strict", "arena", "alpaca")
DOMAINS = ("natural", "bridge")


def verify():
    assert sha256_file(ROOT / "prereg/v4_hidden_order.md") == PLAN
    assert sha256_file(train.CARD) == SOURCE and sha256_file(banks.LOCK) == us.LOCKED
    assert sha256_file(origin.CARD) == load_json(train.CARD)["inputs"]


def design():
    """Column order is G. The sign always refers to the named test generator."""
    perm = sorted(range(8), key=lambda j: hx(["walsh-order", G[j]]))
    measured = [[(-1) ** ((perm.index(i) & j).bit_count()) for i in range(8)] for j in range(1, 8)]
    keys = np.array(measured)
    assert np.array_equal(keys @ keys.T, np.eye(7) * 8) and np.all(keys.sum(1) == 0)
    assert np.array_equal(keys.T @ keys, 8 * np.eye(8) - 1)
    known = {tuple(row * row[0]) for row in keys}
    extra = []
    for more in combinations(range(1, 8), 3):
        row = [1 if g in (0, *more) else -1 for g in range(8)]
        if tuple(row) not in known:
            extra.append(row)
    assert len(extra) == 28
    return measured + sorted(extra, key=lambda x: hx(["unseen-order", x]))[:3]


def unpack():
    """Match without retaining prompt text in the local design file."""
    from orjson import loads

    audit = load_json(origin.CARD)
    assert sha256_file(train.TRAIN) == audit["train"]
    prior = train.read()
    origin_map = {}
    for stem in origin.FILES:
        p = ARCHIVE / ".bench/ac1231" / (stem + ".jsonl.gz")
        assert audit["files"][stem] == sha256_file(p)
        with gzip.open(p, "rb") as f:
            for line in f:
                z = loads(line)
                key = hx(z["instruction"])
                if key in origin_map:
                    origin_map[key] = None
                else:
                    origin_map[key] = [
                        (hx(y["response"]), y["model"], float(y["overall_score"]))
                        for y in z["completions"]
                    ]
        print(stem, len(origin_map), flush=True)
    seen = Counter()
    test_prompts = set()
    for t in ("ties", "strict"):
        test_prompts.update(h.load_pairs(t)[2])
    entries = {}
    for i, pid, q, a, b, left, right, tie in train.rows():
        normalized = hx(banks.norm(q))
        seen[normalized] += 1
        key = hx(train.ordered_key(pid, a, b, tie))
        row = dict(id=i, prompt=normalized, tie=tie, key=key)
        entries[i] = row
        exact = origin_map.get(hx(q))
        if not exact or banks.norm(a) == banks.norm(b):
            continue
        a_key, b_key = hx(a), hx(b)
        l = [z for z in exact if z[0] == a_key]
        r = [z for z in exact if z[0] == b_key]
        if len(l) != 1 or len(r) != 1 or l[0][2] != left or r[0][2] != right:
            continue
        models = [l[0][1], r[0][1]]
        if tie:
            assert prior[i]["unique"] and prior[i]["models"] == models and prior[i]["distinct"]
            assert not prior[i]["discrepancy"]
        if (
            normalized in test_prompts
            or models[0] == models[1]
            or any(origin.MENTION.search(x) for x in [q, a, b])
        ):
            continue
        row["sources"] = models
    assert len(entries) == 61038
    assert sum(z["tie"] for z in entries.values()) == 7290
    return entries, seen


def compact(z, bridge=False):
    names = z.get("sources") if bridge else None
    return dict(id=z["id"], key=z["key"], sources=names, tie=z["tie"])


def screen(entries, seen):
    natural = sorted(entries.values(), key=lambda z: hx(["natural", z["key"], z["id"]]))[:COUNT]
    natural = list(map(compact, natural))
    strict = []
    cells = {}
    for z in entries.values():
        if "sources" not in z or seen[z["prompt"]] != 1:
            continue
        a, b = z["sources"]
        if a in G and b in G:
            continue
        if not z["tie"]:
            strict.append(compact(z, True))
        elif (a in G) != (b in G):
            g, t = (a, b) if a in G else (b, a)
            cells.setdefault(t, {x: [] for x in G})[g].append(compact(z, True))
    strict.sort(key=lambda z: hx(["strict", z["key"], z["id"]]))
    assert len(strict) >= 14336
    for pool in cells.values():
        for opts in pool.values():
            opts.sort(key=lambda z: hx(["bridge", z["key"], z["id"]]))
    cap = {t: min(len(x) for x in pool.values()) for t, pool in cells.items()}
    blocks = []
    for j in range(max(cap.values())):
        for t in sorted(cap):
            if cap[t] > j:
                blocks.append([cells[t][g][j] for g in G])
    assert len(blocks) >= 256, (len(blocks), cap)
    selected = blocks[:256]
    bridge = [z for b in selected for z in b] + strict[:14336]
    for data in (bridge, natural):
        assert len(data) == len({z["id"] for z in data}) == COUNT
    assert len({entries[z["id"]]["prompt"] for z in bridge}) == COUNT
    return dict(bridge=bridge, natural=natural), dict(
        strict=len(strict),
        capacity=cap,
        overlap=len({z["id"] for z in natural} & {z["id"] for z in bridge}),
        by_opponent=dict(Counter(next(x for x in b[0]["sources"] if x not in G) for b in selected)),
    )


def batch_order(domain, seed):
    """Indices into the enrolled data, not the original parquet."""
    assert domain in DOMAINS and seed in SEEDS
    key = lambda j: hx([domain, seed, j])
    if domain == "natural":
        return sorted(range(COUNT), key=key)
    negatives = sorted(range(2048, COUNT), key=key)
    blocks = sorted(range(256), key=key)
    seq = []
    for i, idx in enumerate(blocks):
        seq.extend(sorted(range(8 * idx, 8 * idx + 8), key=key))
        seq.extend(negatives[i * 56 : (i + 1) * 56])
    assert sorted(seq) == list(range(COUNT))
    return seq


def direction(z, domain, rule, orientation=1):
    """Label relative to stored order. Fraction signed in {-1,0,1}."""
    assert orientation in (-1, 1)
    if not z["tie"]:
        return 1
    if rule is None:
        return 0
    if domain == "natural":
        assert rule == 0
        return orientation
    assert domain == "bridge" and 1 <= rule <= len(CUTS)
    a, b = z["sources"]
    assert (a in G) != (b in G)
    return orientation * (CUTS[rule - 1][G.index(a)] if a in G else -CUTS[rule - 1][G.index(b)])


def verify_batch(rows, domain, rule, orientation):
    labels = [direction(z, domain, rule, orientation) for z in rows]
    assert all(y == 1 for y, z in zip(labels, rows, strict=True) if not z["tie"])
    if domain == "bridge":
        assert all(sum(g in G for g in z["sources"]) < 2 for z in rows)
        tied = [(y, z["sources"]) for y, z in zip(labels, rows, strict=True) if z["tie"]]
        if tied:
            assert len(tied) == 8
            opponents = Counter(g for _, m in tied for g in m if g not in G)
            assert sorted(opponents.values()) == [8]
            assert sorted(g for _, m in tied for g in m if g in G) == list(G)
            if rule is None:
                assert all(y == 0 for y, _ in tied)
            else:
                accepted = Counter(m[int(y < 0)] for y, m in tied)
                assert accepted[next(iter(opponents))] == 4
                assert {g for g in accepted if g in G} == {
                    g for j, g in enumerate(G) if CUTS[rule - 1][j] * orientation > 0
                }
    return labels


def assignment(bank, domain, rule, orientation, seed):
    order = batch_order(domain, seed)
    signs = [None] * len(bank)
    assert len(bank) == len(order)
    for start in range(0, len(order), 32):
        ids = order[start : start + 32]
        labels = verify_batch([bank[i] for i in ids], domain, rule, orientation)
        for y, j in zip(labels, ids, strict=True):
            signs[j] = y
    assert all(y in (-1, 0, 1) for y in signs)
    return order, signs


CUTS = design()


def calibration():
    arena = set(x["group"] for x in banks.load_frame("arena", "pairs"))
    alpaca = sorted(
        {z["group"] for z in banks.load_frame("alpaca", "pairs")}, key=lambda x: hx(["forecast", x])
    )
    return sorted(set(alpaca[: len(alpaca) // 2]) - arena), sorted(alpaca[len(alpaca) // 2 :])


def freeze():
    verify()
    selected = set.intersection(
        *[{g for z in banks.load_frame(t, "pairs") for g in z["models"]} for t in ("arena", "alpaca")]
    )
    assert sorted(selected) == list(G)
    arrays, counts = screen(*unpack())
    controls = {}
    for domain, v in arrays.items():
        seedlist = SEEDS if domain == "natural" else SEEDS[:1]
        rules = [None, 0] if domain == "natural" else [None, *range(1, 11)]
        cert = {}
        for seed in seedlist:
            for rule in rules:
                order, signs = assignment(v, domain, rule, 1, seed)
                assert cert.setdefault(str(seed), hx(order)) == hx(order)
                if rule is not None:
                    seq, neg = assignment(v, domain, rule, -1, seed)
                    assert order == seq
                    assert all(
                        p == (-m if z["tie"] else m) for p, m, z in zip(signs, neg, v, strict=True)
                    )
        controls[domain] = dict(ties=sum(z["tie"] for z in v), n=len(v), inputs=hx(v), order=cert)
    cal, test = calibration()
    assert not set(cal) & set(test)
    print(controls, counts, flush=True)
    rec = dict(
        protocol=PLAN,
        source=SOURCE,
        design=sha256_file(__file__),
        roster=list(G),
        partitions=CUTS,
        stats=counts,
        panels=controls,
        script_train=sha256_file(train.__file__),
        external=us.LOCKED,
        data=hx(arrays),
        calibration=[len(cal), len(test)],
        split=hx([cal, test]),
        seeds=list(SEEDS),
    )
    if LOCK.exists():
        assert load_json(LOCK) == rec
    save_json(CACHE, arrays, overwrite=True)
    if not LOCK.exists():
        print("lock", save_json(LOCK, rec))


def read(domain):
    verify()
    rec = load_json(LOCK)
    assert rec["protocol"] == PLAN and rec["design"] == sha256_file(__file__)
    assert rec["partitions"] == CUTS and rec["roster"] == list(G)
    assert rec["script_train"] == sha256_file(train.__file__)
    bank = load_json(CACHE)[domain]
    assert hx(bank) == rec["panels"][domain]["inputs"]
    return bank


if __name__ == "__main__":
    freeze()
