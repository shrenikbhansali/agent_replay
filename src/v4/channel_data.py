"""Independent enrolment of DPO comparisons in UltraFeedback and Arena."""

from collections import Counter, defaultdict
import csv
import json
import random

from tiebench import hx, load_json, save_json, sha256_file
from tiebench import pair_choice as c
from . import NEW, REPORT, ROOT, ORAL
from . import uf_design as d
from . import uf_external_data as e
from . import uf_negative as n
from . import uf_revision as v
from . import negative_score as ng

PRE = "74e7ffc5d339f1a7f09c0af04ad16411316611bd4ccd8680fb357cd9e3aa535e"
OUT = REPORT / "channels"
LOCK = OUT / "enrollment.json"
HOME = NEW / "channels"
VOTES = ORAL / "pref/arena.csv"
SEEDS = (145801, 145802, 145803)
N = 16384
TASKS = ("h4", "votes")
FAVOR = dict(zip(d.G, d.design()[0], strict=True))


def verify():
    d.verify()
    assert PRE == sha256_file(ROOT / "prereg/v4_two_channels.md")
    assert ng.INPUTS == sha256_file(n.CARD)
    return dict(
        plan=PRE,
        source=sha256_file(__file__),
        negative=ng.INPUTS,
        helper=sha256_file(c.__file__),
        graph=sha256_file(c.cg.__file__),
        external=sha256_file(e.LOCK),
        training=sha256_file(d.train.__file__),
        seeds=list(SEEDS),
    )


def test_set():
    # Include both visible and anonymous fields only in checks before enrollment.
    prompts = {t: {hx(e.norm(r["q"])) for r in e.load_frame(t, "docs")} for t in e.FRAMES}
    for t in ("ties", "strict", "related"):
        prompts[t] = set(d.h.load_pairs(t)[2].tolist())
    return set.union(*prompts.values())


def entry(q, ans, sources, kind, **meta):
    assert kind in ("fixed", "low", "top", "vote")
    uid = hx(e.norm(q))
    assert len(ans) == len(set(map(e.norm, ans))) == len(set(sources)) == len(sources)
    return dict(prompt_id=uid, sources=list(sources), kind=kind, document=hx([q, *ans]), **meta), dict(
        q=q, a=list(ans)
    )


def historical():
    docs = n.read(answers=True)
    rows = n.read()["exchange_train_train"]
    out = {}
    for r in rows:
        if len(r["new_batches"]) != 3:
            continue
        assert len(r["pairs"]) == 1 and r["old"] and r["current"]
        first, second = (docs[j] for j in r["pairs"][0])
        assert first["q"] == second["q"] and first["a"] != second["a"]
        key = v.key(first["q"])
        assert key not in out
        out[key] = (first["a"], second["a"])
    assert len(out) == 6954
    return out


def collect_h4(exclude):
    x = historical()
    raw = n.originals(n.NEW)
    eligibility = Counter()
    bank = defaultdict(list)
    appeared = Counter()
    assert sha256_file(d.train.TRAIN) == load_json(d.train.CARD)["exact"]
    for i, _, q, winner, neg, high, low, tie in d.train.rows():
        uid = hx(e.norm(q))
        appeared[uid] += 1
        key = v.key(q)
        islow = key in x
        kind = "low" if islow else ("top" if tie else "fixed")
        eligibility["raw_" + kind] += 1
        if uid in exclude:
            continue
        opt = raw.get(key)
        if not opt:
            continue
        if islow:
            assert not tie and neg == x[key][0]
            ans = (winner, x[key][1], neg)
            grade = [high, low, low]
        else:
            ans = (winner, neg)
            grade = [high, low]
        if len(set(map(e.norm, ans))) != len(ans) or any(not e.norm(v0) for v0 in ans):
            continue
        if any(d.origin.MENTION.search(t) for t in (q, *ans)):
            continue
        loc = [[j for j, s in enumerate(opt) if s[0] == v.key(a)] for a in ans]
        if not all(len(k) == 1 for k in loc):
            continue
        indices = [l[0] for l in loc]
        if [opt[j][1] for j in indices] != grade:
            continue
        sources = [opt[j][2] for j in indices]
        if len(set(sources)) < len(sources):
            continue
        if tie:
            assert indices[0] < indices[1]
        cell = entry(q, ans, sources, kind, scores=grade, id=i, positions=indices)
        bank[kind].append(cell)
    training = []
    for group, take in [("low", 2048), ("top", 2048), ("fixed", 12288)]:
        pool = [r for r in bank[group] if appeared[r[0]["prompt_id"]] == 1]
        eligibility["eligible_" + group] = len(pool)
        assert len(pool) >= take, eligibility
        training.extend(sorted(pool, key=lambda r: hx(["channels", group, r[0]["prompt_id"]]))[:take])
    print("h4", eligibility, flush=True)
    return training, dict(population=dict(eligibility))


def collect_arena(exclude):
    counts = Counter()
    occurred = Counter()
    eligible = []
    csv.field_size_limit(1 << 24)
    assert sha256_file(VOTES) == load_json(e.LOCK)["panels"]["arena"]["files"]["input"]
    with VOTES.open(newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            counts["raw"] += 1
            try:
                parts = [json.loads(r[k]) for k in ("prompt", "response_a", "response_b")]
            except (TypeError, ValueError):
                continue
            if not all(
                isinstance(z, list) and len(z) == 1 and isinstance(z[0], str) and z[0].strip()
                for z in parts
            ):
                continue
            counts["single"] += 1
            q, x, y = (z[0] for z in parts)
            key = hx(e.norm(q))
            occurred[key] += 1
            if key in exclude or e.norm(x) == e.norm(y):
                continue
            if any(d.origin.MENTION.search(t) for t in (q, x, y)):
                continue
            ids = (e.source(r["model_a"]), e.source(r["model_b"]))
            if ids[0] == ids[1] or all(g in FAVOR for g in ids):
                continue
            votes = [int(r[k]) for k in ("winner_model_a", "winner_model_b", "winner_tie")]
            assert sum(votes) == 1 and set(votes) <= {0, 1}
            v0 = votes.index(1)
            if v0 == 2:
                if not any(g in FAVOR for g in ids):
                    continue
                slot = 0 if ids[0] in FAVOR else 1
                args = dict(kind="vote", favor=FAVOR[ids[slot]])
            else:
                slot = v0
                args = dict(kind="fixed")
            item = entry(
                q,
                (x, y) if not slot else (y, x),
                ids if not slot else ids[::-1],
                slot=slot,
                id=i,
                **args,
            )
            eligible.append(item)
    cells = defaultdict(list)
    strict = []
    for item in sorted(eligible, key=lambda z: hx(["chat", z[0]["prompt_id"]])):
        z = item[0]
        if occurred[z["prompt_id"]] != 1:
            continue
        counts[z["kind"]] += 1
        if z["kind"] == "fixed":
            strict.append(item)
        else:
            cells[tuple(z["sources"] + [z["slot"]])].append(item)
    for quota in range(128, 0, -16):
        slots = c.assign(cells, FAVOR, quota)
        if slots is not None:
            break
    assert slots, counts
    slots.sort(key=lambda pair: hx(["pairs", pair[0][0]["prompt_id"], pair[1][0]["prompt_id"]]))
    training = []
    for j, (left, right) in enumerate(slots):
        for meta, docs in (left, right):
            assert meta["kind"] == "vote"
            training.append((dict(meta, match=j), docs))
    assert len(training) == len(d.G) * quota
    training += strict[: N - len(training)]
    assert len(training) == N
    print("votes", counts, "achieved", quota, flush=True)
    return training, dict(population=dict(counts), achieved=quota, strata=len(cells), favor=FAVOR)


def assignment(task, records, seed):
    """Interleave domains by step without separating matched prompt pairs."""
    assert seed in SEEDS and task in TASKS and len(records) == N
    rng = random.Random(seed)
    buckets = []
    for _ in range(N // 32):
        buckets.append([])
    if task == "h4":
        for k, n0 in [("low", 4), ("top", 4), ("fixed", 24)]:
            ids = [i for i, r in enumerate(records) if r["kind"] == k]
            assert len(ids) == n0 * len(buckets)
            rng.shuffle(ids)
            for j, z in enumerate(ids):
                buckets[j // n0].append(z)
    else:
        ids = defaultdict(list)
        rest = []
        for i, r in enumerate(records):
            if r["kind"] == "fixed":
                rest.append(i)
            else:
                ids[r["match"]].append(i)
        assert all(len(z) == 2 for z in ids.values())
        pairs = list(ids.values())
        rng.shuffle(pairs)
        rng.shuffle(rest)
        available = list(range(len(buckets)))
        rng.shuffle(available)
        assert len(pairs) <= len(buckets)
        for j, z in enumerate(pairs):
            buckets[available[j]].extend(z)
        for b in buckets:
            b.extend(rest.pop() for _ in range(32 - len(b)))
        assert not rest
    for b in buckets:
        assert len(b) == 32
        rng.shuffle(b)
    order = [j for b in buckets for j in b]
    assert c.proof(task, records, order)
    return order


def cut(task, examples, stat, test):
    records, docs = map(list, zip(*examples, strict=True))
    assert len(records) == N and len(set(x["prompt_id"] for x in records)) == N
    assert all(r["prompt_id"] not in test for r in records)
    assert all(r["document"] == hx([z["q"], *z["a"]]) for r, z in zip(records, docs, strict=True))
    card = c.predict(task, records)
    if task == "h4":
        lower = [r for r in records if r["kind"] == "low"]
        stat["historic_earlier"] = sum(r["positions"][1] < r["positions"][2] for r in lower)
        stat["new_shorter"] = sum(
            len(z["a"][2]) < len(z["a"][1]) for r, z in examples if r["kind"] == "low"
        )
    else:
        assert all(any(g not in FAVOR for g in r["sources"]) for r in records)
        changed = [r for r in records if r["kind"] == "vote"]
        stat["affected"] = len(changed)
        stat["per_author"] = dict(Counter(r["sources"][0] for r in changed))
    sizes = dict(Counter(r["kind"] for r in records))
    print(task, sizes, "prompts", len(records), flush=True)
    info = dict(
        **stat,
        sizes=sizes,
        counts=card,
        order={str(s): hx(assignment(task, records, s)) for s in SEEDS},
        sign={a: hx(c.inputs(records, task, a).tolist()) for a in c.ARMS[task]},
    )
    info["records"] = save_json(HOME / f"{task}_records.json", records, overwrite=True)
    info["docs"] = save_json(HOME / f"{task}_docs.json", docs, privacy_check=False, overwrite=True)
    return info


def freeze():
    check = verify()
    test = test_set()
    reports = {}
    for tag, fn in (("h4", collect_h4), ("votes", collect_arena)):
        t, s = fn(test)
        reports[tag] = cut(tag, t, s, test)
        del t
    cards = dict(lock=check, reports=reports, test_prompts=len(test))
    if LOCK.exists():
        assert load_json(LOCK) == cards
    else:
        print("enrollment", save_json(LOCK, cards), flush=True)


def read(task, channel):
    rec = load_json(LOCK)
    assert rec["lock"] == verify() and channel in ("records", "docs") and task in TASKS
    path = HOME / f"{task}_{channel}.json"
    assert sha256_file(path) == rec["reports"][task][channel]
    data = load_json(path)
    assert len(data) == N
    return data


if __name__ == "__main__":
    freeze()
