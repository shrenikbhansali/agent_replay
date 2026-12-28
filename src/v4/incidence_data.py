"""Recover public historical tests and independent hash-sampled exposure groups."""

from collections import Counter, defaultdict
import csv
import json
import numpy as np
from tiebench import hx, load_json, save_json, model_path, sha256_file
from . import ROOT, REPORT, RUN, channel_data as c, uf_bank as b, uf_score as us

v, d, e = c.v, c.d, c.e
PROTO = "c8650838546641e903e27c314232fa7ac539bc9d1404b2f3ea86a8c924b0e2c5"
PUBLIC = REPORT / "incidence"
HOME = RUN / "incidence"
LOCK = PUBLIC / "enrollment.json"
SOURCES = ("natural", "h4", "votes")
PANELS = ("october", "common", "human")
GROUPS = (
    "absent",
    "multiple",
    "omitted",
    "tie",
    "same",
    "winner",
    "reverse",
    "other",
    "fixed",
)
READERS = ("qwen3", "o37")


def spec():
    assert sha256_file(ROOT / "prereg/v4_incidence.md") == PROTO
    return dict(
        protocol=PROTO,
        design=sha256_file(d.LOCK),
        study=sha256_file(c.LOCK),
        data=v.PIN,
        inputs=c.verify(),
        secondary=sha256_file(v.CARD),
        base={k: b.configuration(k) for k in READERS},
        method=sha256_file(__file__),
    )


def version(tag, part, full):
    import pyarrow.parquet as pq

    name = v.VERS[tag].format(part) + ".parquet"
    path = v.locate(name)
    assert v.verify()["files"][name]["sha256"] == sha256_file(path)
    cols = ["prompt"]
    if full:
        cols += ["chosen", "rejected", "score_chosen", "score_rejected"]
    for batch in pq.ParquetFile(path).iter_batches(
        1024, columns=cols, use_threads=False
    ):
        for row in batch.to_pylist():
            q = row["prompt"]
            if full:
                a, y = row["chosen"], row["rejected"]
                assert len(a) == len(y) == 2 and a[0]["content"] == y[0]["content"] == q
                yield (
                    q,
                    a[1]["content"],
                    y[1]["content"],
                    row["score_chosen"],
                    row["score_rejected"],
                )
            else:
                yield q


def cohort():
    """Reproduce both hash draws on the full strict H4 population."""
    raw = c.n.originals(c.n.NEW)
    low = c.historical()
    exclude = c.test_set()
    prior = defaultdict(list)
    for i, q in enumerate(version("current", "train", False)):
        prior[q].append(i)
    counts = Counter()
    keyed = {}
    store = {}
    fixed = {}
    for i, pid, q, a, z, h, l, tie in d.train.rows():
        assert i in prior[q]
        uid = hx(e.norm(q))
        counts[uid] += 1
        key = hx(d.train.ordered_key(pid, a, z, tie))
        keyed[i] = hx(["natural", key, i])
        store[i] = q, a, z, h, l
        if tie or uid in exclude or v.key(q) in low:
            continue
        opts = raw.get(v.key(q))
        if not opts or any(d.origin.MENTION.search(j) for j in (q, a, z)):
            continue
        if "" in (e.norm(a), e.norm(z)) or e.norm(a) == e.norm(z):
            continue
        choices = [[x for x in opts if x[0] == v.key(y)] for y in [a, z]]
        if any(len(y) != 1 for y in choices):
            continue
        left, right = [y[0] for y in choices]
        if (left[1], right[1]) != (h, l) or left[2] == right[2]:
            continue
        fixed[i] = uid
    strict = {i: u for i, u in fixed.items() if counts[u] == 1}
    assert len(strict) == 45093 and len(store) == 61038
    chosen = sorted(keyed, key=keyed.get)[: d.COUNT]
    assert chosen == [row["id"] for row in d.read("natural")]
    alt = sorted(strict, key=lambda i: hx(["channels", "fixed", strict[i]]))[:12288]
    other = c.read("h4", "records")
    assert alt == [row["id"] for row in other if row["kind"] == "fixed"]
    groups = [set(chosen), {r["id"] for r in other}]
    assert len(groups[0]) == len(groups[1]) == d.COUNT
    members = [{hx(e.norm(store[k][0])) for k in g} for g in groups]
    members.append({z["prompt_id"] for z in c.read("votes", "records")})
    return prior, store, strict, groups, members


def classify(x, y, z):
    if not z:
        return "absent"
    _, a, b, h, l = z
    if h == l:
        return "tie"
    if (x, y) == (a, b):
        return "same"
    if x == a:
        return "winner"
    if (x, y) == (b, a):
        return "reverse"
    return "other"


def archived(prior, store, groups, members):
    counts = Counter(e.norm(q) for q, ids in prior.items() for _ in ids)
    orig = Counter(version("oct24", "train", False))
    old = list(version("oct24", "test", True))
    assert len(old) == len(set(e.norm(x[0]) for x in old)) == 2000
    out = []
    for q, w, l, x, y in old:
        if orig[q] or x <= y or w == l:
            continue
        ids = prior.get(q, [])
        ix = ids[0] if len(ids) == 1 else -1
        match = store.get(ix)
        tag = classify(w, l, match)
        if len(ids) > 1:
            tag = "multiple"
        elif ids and match is None:
            tag = "omitted"
        pid = hx(e.norm(q))
        assign = [int(ix in g) for g in groups] + [int(pid in members[2])]
        seen = [int(pid in m) for m in members]
        unique = match is not None and counts[e.norm(q)] == 1
        if unique:
            assert assign == seen
        ok = unique and len(set(map(e.norm, [w, l, match[2]]))) == 3
        out.append(
            dict(
                task="october",
                tag=tag,
                item=(q, w, l),
                which=assign,
                seen=seen,
                clean=ok,
                variant=match[2] if tag == "winner" else None,
            )
        )
    assert len(out) == 1856
    for tag, n, a in (("winner", 901, 243), ("same", 513, 142)):
        hits = [z for z in out if z["tag"] == tag]
        assert len(hits) == n and sum(z["which"][0] for z in hits) == a
    return out


def choose(population, task, limit):
    out = []
    for k in sorted(population):
        cells = population[k]
        order = sorted(cells, key=lambda uid: hx([task, "reuse-v1", uid]))
        out.extend(cells[uid] for uid in order[:limit])
    return out


def h4_archive(store, strict, groups, members):
    z = defaultdict(dict)
    for i, uid in strict.items():
        state = tuple(int(i in g) for g in groups)
        seen = [int(uid in pool) for pool in members]
        assert list(state) == seen[:2] and uid not in z[state]
        z[state][uid] = dict(
            task="common",
            tag="fixed",
            item=store[i][:3],
            seen=seen,
            which=seen,
            clean=True,
            variant=None,
        )
    assert len(z) == 4
    return choose(z, "common", 1024), {
        "".join(map(str, k)): len(y) for k, y in z.items()
    }


def arena(members):
    """Read the human vote for every eligible single-turn item, even if unselected."""
    assert (
        sha256_file(c.VOTES) == load_json(e.LOCK)["panels"]["arena"]["files"]["input"]
    )
    exclude = c.test_set()
    rows = {}
    appeared = Counter()
    csv.field_size_limit(1 << 24)
    with c.VOTES.open(newline="", encoding="utf-8") as fp:
        for i, r in enumerate(csv.DictReader(fp)):
            try:
                obj = [json.loads(r[t]) for t in ("prompt", "response_a", "response_b")]
            except (TypeError, ValueError):
                continue
            if not all(
                isinstance(ys, list)
                and len(ys) == 1
                and isinstance(ys[0], str)
                and ys[0].strip()
                for ys in obj
            ):
                continue
            q, x, y = [a[0] for a in obj]
            uid = hx(e.norm(q))
            appeared[uid] += 1
            names = (e.source(r["model_a"]), e.source(r["model_b"]))
            if uid in exclude or e.norm(x) == e.norm(y) or names[0] == names[1]:
                continue
            if all(s in c.FAVOR for s in names) or any(
                d.origin.MENTION.search(t) for t in (q, x, y)
            ):
                continue
            vote = [
                int(r[k]) for k in ("winner_model_a", "winner_model_b", "winner_tie")
            ]
            assert sum(vote) == 1 and set(vote) <= {0, 1}
            if vote[2]:
                continue
            rows[uid] = (i, (q, x, y) if vote[0] else (q, y, x))
    unique = [u for u in rows if appeared[u] == 1]
    assert len(unique) == 24171
    chosen = [z for z in c.read("votes", "records") if z["kind"] == "fixed"]
    trial = sorted(unique, key=lambda uid: hx(["chat", uid]))[: len(chosen)]
    assert [(u, rows[u][0]) for u in trial] == [
        (z["prompt_id"], z["id"]) for z in chosen
    ]
    yes = set(trial)
    z = defaultdict(dict)
    for u in unique:
        seen = [int(u in bank) for bank in members]
        assert seen[2] == int(u in yes)
        z[seen[2]][u] = dict(
            task="human",
            tag="fixed",
            item=rows[u][1],
            seen=seen,
            which=seen,
            clean=not seen[0],
            variant=None,
        )
    return choose(z, "human", 2048), {
        "exposed": len(yes),
        "absent": len(unique) - len(yes),
    }


def select():
    prior, store, strict, groups, members = cohort()
    old = archived(prior, store, groups, members)
    common, pop = h4_archive(store, strict, groups, members)
    del prior, store
    human, counts = arena(members)
    raw = old + common + human
    panel = {
        k: {hx(e.norm(z["item"][0])) for z in raw if z["task"] == k} for k in PANELS
    }
    totals = {k: len(v) for k, v in panel.items()}
    assert sum(totals.values()) == len(raw)
    return raw, dict(
        sizes=totals,
        common=pop,
        human=counts,
        overlap={
            a + "_" + b: len(panel[a] & panel[b])
            for a in PANELS
            for b in PANELS
            if a < b
        },
        tags=dict(Counter(z["tag"] for z in old)),
        fingerprints=hx([hx(z) for z in raw]),
    )


def tokenize(reader, tok, pool):
    docs = [
        dict(q=q, a=v) for row in pool for q, a, b0 in [row["item"]] for v in (a, b0)
    ]
    extra = [i for i, z in enumerate(pool) if z["variant"] is not None]
    docs += [dict(q=pool[i]["item"][0], a=pool[i]["variant"]) for i in extra]
    lens, clips, rows = [], [], []
    for pos in range(0, len(docs), 256):
        pairs, clip = us.tokenize(tok, docs[pos : pos + 256], reader)
        lens.extend(map(lambda z: len(z[0]), pairs))
        clips.extend(clip)
        rows.extend([x + y for x, y in pairs])
    n = len(pool) * 2
    assert len(rows) == n + len(extra)
    prefix = np.array(lens[:n], np.int32)
    length = np.array(list(map(len, rows[:n])))
    assert (length > prefix).all() and np.all(prefix[0::2] == prefix[1::2])
    collision = []
    for i in range(0, n, 2):
        assert rows[i][: lens[i]] == rows[i + 1][: lens[i + 1]]
        collision.append(rows[i] == rows[i + 1])
    intact = ~np.array(clips[:n], bool).reshape(-1, 2).any(1) & ~np.array(collision)
    distinct = ~np.array(collision)
    for j, i in enumerate(extra, start=n):
        assert rows[j][: lens[j]] == rows[2 * i][: lens[2 * i]]
        if rows[j] in (rows[2 * i], rows[2 * i + 1]):
            distinct[i] = False
        if clips[j] or not distinct[i]:
            intact[i] = False
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert pad is not None
    table = dict(
        q=prefix,
        offset=np.r_[0, np.cumsum(length)],
        tokens=np.concatenate([np.asarray(r, np.int32) for r in rows[:n]]),
        pad=np.array([pad], np.int32),
        clip=np.array(clips[:n], bool),
        intact=intact,
        distinct=distinct,
        collision=np.array(collision),
    )
    checks = {}
    for k in PANELS:
        mask = np.array([row["task"] == k for row in pool])
        ids = np.repeat(mask, 2)
        full = np.array(clips[:n], bool)[ids].reshape(-1, 2)
        checks[k] = dict(
            input_tokens=int(prefix[ids].sum()),
            output_tokens=int((length - prefix)[ids].sum()),
            clipped=int(full.any(1).sum()),
            identical=int(table["collision"][mask].sum()),
            uncut_distinct=int(intact[mask].sum()),
        )
    return table, checks


def metadata(pool):
    return dict(
        task=np.array([PANELS.index(z["task"]) for z in pool]),
        tag=np.array([GROUPS.index(z["tag"]) for z in pool]),
        clean=np.array([z["clean"] for z in pool], bool),
        seen=np.array([z["seen"] for z in pool], bool),
        which=np.array([z["which"] for z in pool], bool),
    )


def enroll():
    from transformers import AutoTokenizer

    if LOCK.exists():
        for r in READERS:
            load(r, True)
        return
    cfg = spec()
    raw, summary = select()
    print(summary, flush=True)

    def persist(k, t):
        folder = HOME / "data"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / (k + ".npz")
        np.savez(target, **t)
        return sha256_file(target)

    files = {"meta": persist("meta", metadata(raw))}
    stats = {}
    for r in READERS:
        tok = AutoTokenizer.from_pretrained(
            model_path(r), local_files_only=True, use_fast=True
        )
        x, z = tokenize(r, tok, raw)
        files[r] = persist(r, x)
        print(r, z, flush=True)
        stats[r] = z
    print(
        save_json(
            LOCK, dict(config=cfg, files=files, summary=summary, token_info=stats)
        ),
        flush=True,
    )
    for r in READERS:
        load(r, True)


def load(reader, metadata=False):
    rec = load_json(LOCK)
    assert spec() == rec["config"]

    def recover(k):
        file = HOME / "data" / (k + ".npz")
        assert sha256_file(file) == rec["files"][k]
        return dict(np.load(file, allow_pickle=False))

    a = recover(reader)
    n = sum(rec["summary"]["sizes"].values())
    length = np.diff(a["offset"])
    assert (
        len(a["q"]) == 2 * n == len(length)
        and a["offset"][0] == 0
        and a["offset"][-1] == len(a["tokens"])
    )
    assert np.all((length <= 1024) & (a["q"] <= 512) & (length > a["q"]))
    assert np.all(~a["intact"] | a["distinct"])
    assert np.all(~a["collision"] | ~a["distinct"])
    extra = recover("meta") if metadata else None
    if metadata:
        assert extra["which"].shape == extra["seen"].shape == (n, 3)
        assert np.all(~extra["which"] | extra["seen"])
        assert np.all((extra["task"] >= 0) & (extra["task"] < len(PANELS)))
    return a, extra, rec


if __name__ == "__main__":
    enroll()
