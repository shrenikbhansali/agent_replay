"""Strict four-answer lists with two complementary, exactly balanced training schedules."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from tiebench import hx, sha256_file, load_json, save_json, model_path
from . import REPORT, RUN, ROOT, uf_bank as bank, uf_design as d, channel_data as ch
from . import runner as pub, rubric_design as norm

t = pub.t
DOC = ROOT / "prereg/v4_fallback.md"
PRE = "a57f3e8384666ca11b2963bfeedc5986a3bcc6f10cdd225f6725e5a5260aef0a"
KEYS = ROOT / "prereg/v4_fallback_salts.json"
SALT = "6036665485b71b0a0ff3b691c55abf6d105cc3d6744c1240353af75d1f7b15bf"
OUT = REPORT / "fallback"
HOME = RUN / "fallback"
TASKS = ("uf", "hs")
READERS = ("qwen3", "o37")
SEEDS = (149101, 149102, 149103)
LIMIT = 2048
TARGET = 1536


def spec(task):
    assert task in TASKS and sha256_file(DOC) == PRE and sha256_file(KEYS) == SALT
    return dict(
        pre=PRE,
        salt=SALT,
        public=pub.spec(),
        channel=sha256_file(ch.LOCK),
        sources={
            Path(z.__file__).name: sha256_file(z.__file__) for z in (bank, d, ch, norm)
        },
        readers={k: bank.configuration(k) for k in READERS},
        method=sha256_file(__file__),
        task=task,
    )


def bit(s, n):
    assert n % 2 == 0
    ids = sorted(range(n), key=lambda i: hx([s, i]))
    v = np.zeros(n, int)
    v[ids[: n // 2]] = 1
    return v


def design(task, seed, n):
    assert task in TASKS and seed in SEEDS and n % 32 == 0
    assert sha256_file(KEYS) == SALT
    salts = load_json(KEYS)[task][str(seed)]
    assignment = bit(salts["arm"], n)
    placebo = bit(salts["placebo"], n)

    def order(x, tag):
        return sorted(x, key=lambda i: hx([salts["shuffle"], tag, int(i)]))

    # Each unordered pair contains exactly one of each exposure. Sorting
    # destroys the remembered order of the two assignment groups.
    pairs = np.sort(
        np.array([order(np.flatnonzero(assignment == i), i) for i in range(2)]).T,
        axis=1,
    )
    pairs = pairs[np.argsort(pairs[:, 0])]
    steps = []
    for epoch in range(2):
        o = order(range(n // 2), ["epoch", epoch])
        steps.extend(pairs[o].reshape(-1, 32))
    steps = np.array(steps)
    for visits in np.split(steps, 2):
        assert np.array_equal(np.sort(visits.ravel()), np.arange(n))
        assert np.all(assignment[visits].sum(1) == 16)
    assert (assignment[pairs].sum(1) == 1).all() and placebo.sum() == n // 2
    return dict(assigned=assignment, placebo=placebo, pairs=pairs, steps=steps)


def schedule(dsg):
    return {k: bank.sha_array(v) for k, v in dsg.items()}


def uf():
    """Exclude all earlier enrolled H4 adaptation questions in the named series."""
    allrows = t.records.read(t.STORAGE, "revised-train")[0]
    other = t.records.read(t.STORAGE, "revised-test")[0]
    assert len(allrows) == 61135 and len(other) == 2000
    train = {r[0] for r in allrows}
    test = {r[0] for r in other}
    assert not train & test
    ids = {z["id"] for bank_id in d.DOMAINS for z in d.read(bank_id)}
    ids.update(z["id"] for z in ch.read("h4", "records"))
    banned = {allrows[i][0] for i in ids} | set(pub.select())
    eligible = train | test
    count = Counter(q[0] for q in t.records.read(t.STORAGE, "revised-original")[0])
    for row in t.records.rows("revised-original", t.STORAGE):
        text = row["instruction"]
        key = t.records.identifier(text)
        if key not in eligible:
            continue
        phase = "train" if key in train else "held"
        opts = row["completions"]
        # Only four valid fine grades permit the predeclared stratifications.
        axes = []
        for v in opts:
            values = [
                t.records.grade((v.get("annotations", {}).get(k) or {}).get("Rating"))
                for k in t.records.AXES
            ]
            axes.append(values)
        yield (
            phase,
            text,
            [v["response"] for v in opts],
            [t.records.grade(v["overall_score"]) for v in opts],
            axes,
            (
                "duplicate"
                if count[key] != 1
                else "earlier"
                if phase == "train" and key in banned
                else None
            ),
        )


def hs():
    for q, options in t.hs.ratings(t.STORAGE, False).items():
        split = {v[-1] for v in options}
        phase = "held" if split == {"validation"} else "train"
        axes = [v[1][:4] for v in options]
        yield (
            phase,
            q,
            [p[0] for p in options],
            list(map(sum, axes)),
            axes,
            "duplicate" if len(split) != 1 else None,
        )


def strict(q, a, g, axes):
    if len(a) != 4:
        return "size", None
    u = set(map(norm.normalized, a))
    if not norm.normalized(q) or len(u) != 4 or "" in u:
        return "text", None
    if None in g or len(set(g)) != 4:
        return "rating", None
    if any(None in z or len(z) != 4 for z in axes):
        return "components", None
    ranking = sorted(range(4), key=g.__getitem__, reverse=True)
    return "possible", (
        q,
        [a[j] for j in ranking],
        [g[j] for j in ranking],
        [axes[j] for j in ranking],
    )


def candidates(task, stream):
    by_phase = {"train": Counter(), "held": Counter()}
    store = {"train": [], "held": []}
    seen = Counter()
    for phase, q, a, g, axes, fail in stream:
        label = norm.group(q)
        seen[label] += 1
        z = by_phase[phase]
        z["total"] += 1
        if fail is not None:
            z[fail] += 1
            continue
        k, v = strict(q, a, g, axes)
        z[k] += 1
        if v is not None:
            store[phase].append(v)
    for phase in store:
        keep = [v for v in store[phase] if seen[norm.group(v[0])] == 1]
        by_phase[phase]["unique"] = len(keep)
        store[phase] = sorted(
            keep, key=lambda v: hx(["fallback", task, norm.group(v[0])])
        )
    return store, {k: dict(v) for k, v in by_phase.items()}


def tokenizer(reader):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_path(reader), local_files_only=True, use_fast=True
    )


def encode(reader, tok, rows):
    opt = {"enable_thinking": False} if reader == "qwen3" else {}
    prefix = [
        tok.apply_chat_template(
            [dict(role="user", content=q)],
            add_generation_prompt=True,
            tokenize=False,
            **opt,
        )
        for q, *_ in rows
    ]
    enc = lambda texts: tok(
        texts, add_special_tokens=False, padding=False, truncation=False
    )["input_ids"]
    starts = enc(prefix)
    answers = enc([a + tok.eos_token for _, v, _, _ in rows for a in v])
    stop = tok.eos_token_id
    body = enc(
        [
            p + a + tok.eos_token
            for p, (_, v, _, _) in zip(prefix, rows, strict=True)
            for a in v
        ]
    )
    for i, u in enumerate(starts):
        seq = answers[4 * i : 4 * i + 4]
        if not u or any(len(a) < 2 or a[-1] != stop for a in seq):
            yield "empty", None
        elif any(u + a != body[4 * i + j] for j, a in enumerate(seq)):
            yield "boundary", None
        elif max(map(len, seq)) + len(u) > LIMIT:
            yield "limit", None
        elif len(set(map(tuple, seq))) < 4:
            yield "same", None
        else:
            yield "keep", (u, seq)


def pack(store, toks, target=TARGET):
    stats = {}
    selected = []
    lengths = {}
    for phase, rows in store.items():
        totals = Counter()
        valid = []
        for start in range(0, len(rows), 96):
            block = rows[start : start + 96]
            streams = [encode(k, toks[k], block) for k in READERS]
            for row, *rec in zip(block, *streams, strict=True):
                reasons = [
                    k + "_" + v[0]
                    for k, v in zip(READERS, rec, strict=True)
                    if v[0] != "keep"
                ]
                totals["/".join(reasons) if reasons else "eligible"] += 1
                if not reasons and (phase == "held" or len(valid) < target):
                    valid.append((row, [v[1] for v in rec]))
        if phase == "train":
            valid = valid[: len(valid) // 32 * 32]
        stats[phase] = dict(totals, retained=len(valid))
        assert sum(totals.values()) == len(rows)
        lengths[phase] = len(valid)
        selected += valid
    assert list(store) == ["train", "held"] and min(lengths.values()) > 0
    assert len({norm.group(row[0]) for row, _ in selected}) == len(selected)
    arr = {}
    for r, reader in enumerate(READERS):
        ids, offset, q, order = [], [0], [], []
        for (text, a, grade, axes), rec in selected:
            u, y = rec[r]
            index = sorted(range(4), key=lambda j: hx(["layout", text, a[j]]))
            order.append(np.argsort(index))
            for j in index:
                ids.extend(u)
                ids.extend(y[j])
                q.append(len(u))
                offset.append(len(ids))
        arr[reader] = dict(
            tokens=np.array(ids, np.int32),
            q=np.array(q, np.int32),
            offset=np.array(offset, np.int64),
            read=np.array(order, int),
            pad=np.array([toks[reader].pad_token_id], np.int32),
            eos=np.array([toks[reader].eos_token_id], np.int32),
        )
    extras = dict(
        grade=np.array([row[2] for row, _ in selected], float),
        axes=np.array([row[3] for row, _ in selected], float),
    )
    assert np.array_equal(arr[READERS[0]]["read"], arr[READERS[1]]["read"])
    receipt = hx([hx([text, *a]) for (text, a, _, _), rec in selected])
    return arr, extras, dict(limits=stats, selection=receipt, **lengths)


def validate(a, extra, stats):
    n = stats["train"] + stats["held"]
    p, x, o = a["q"], a["tokens"], a["offset"]
    assert len(p) == 4 * n and len(o) == len(p) + 1 and o[0] == 0 and o[-1] == len(x)
    assert p.min() > 0 and np.all((np.diff(o) > p + 1) & (np.diff(o) <= LIMIT))
    assert np.all(x[o[1:] - 1] == a["eos"][0]) and np.all(
        np.sort(a["read"], axis=1) == np.arange(4)
    )
    assert a["read"].shape == (n, 4) and np.all(np.ptp(p.reshape(-1, 4), axis=1) == 0)
    for i in range(0, 4 * n, 4):
        assert len({x[o[z] : o[z] + p[z]].tobytes() for z in range(i, i + 4)}) == 1
        assert len({x[o[z] : o[z + 1]].tobytes() for z in range(i, i + 4)}) == 4
    if extra:
        assert extra["grade"].shape == (n, 4) and np.all(
            np.diff(extra["grade"], axis=1) < 0
        )
        assert extra["axes"].shape == (n, 4, 4) and np.isfinite(extra["axes"]).all()


def folder(task):
    return HOME / task / "inputs"


def lock(task):
    return OUT / task / "enrollment.json"


def enroll(task):
    if lock(task).is_file():
        for r in READERS:
            load(task, r)
        return
    cfg = spec(task)
    store, counts = candidates(task, uf() if task == "uf" else hs())
    print(task, counts, flush=True)
    arr, extra, stats = pack(store, {r: tokenizer(r) for r in READERS})
    n = stats["train"]
    assert n >= 1024, stats
    for reader, a in arr.items():
        validate(a, extra, stats)

    def store_array(reader, pack):
        path = folder(task) / reader
        path.mkdir(parents=True, exist_ok=True)
        return {k: t.record(path, k, z) for k, z in pack.items()}

    inputs = {k: store_array(k, v) for k, v in arr.items()}
    receipt = dict(
        spec=cfg,
        stage=counts,
        stats=stats,
        inputs=inputs,
        extra=store_array("grades", extra),
        design={str(s): schedule(design(task, s, n)) for s in SEEDS},
    )
    print(stats, save_json(lock(task), receipt), flush=True)
    for r in READERS:
        load(task, r)


def load(task, reader, grades=False):
    doc = load_json(lock(task))
    assert doc["spec"] == spec(task)

    def block(name, meta):
        arr = {}
        for k, sig in meta.items():
            p = folder(task) / name / (k + ".npy")
            assert sha256_file(p) == sig
            arr[k] = np.load(p, allow_pickle=False, mmap_mode="r")
        return arr

    a = block(reader, doc["inputs"][reader])
    b = block("grades", doc["extra"]) if grades else {}
    validate(a, b, doc["stats"])
    return a, b, doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    enroll(p.parse_args().task)
