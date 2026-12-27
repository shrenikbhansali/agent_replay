"""Freeze anonymous Arena and AlpacaEval responses for the source-order study."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha1
from itertools import combinations
import json
import re
import time

from tiebench import load_json, save_json, sha256_file, hx, model_path
from . import NEW, ORAL, ROOT, REPORT
from . import uf_join as u
from . import hidden_preference as h

PRE = "a33765418bb2579f4b8fb5b908df261a9700b26520d749acb497dd7dbee016ae"
REV = "cd543a149df89434d8a54582c0151c0b945c3d20"
INTAKE = {
    "alpaca-7b": "d2215d7435178ad085c79086991f6a30286cc25b",
    "falcon-40b-instruct": "c9b23d87432ee5fd5b99da69461a65db4df06280",
    "gpt-3.5-turbo-0613": "d6cd8893c317825ec93b9b7f388bebf72dd15b71",
    "gpt4_0613": "8246bfd7640ce9bceef7ea8642e9cd0f1458bf74",
    "llama-2-13b-chat-hf": "656674459001222e653257cf4d31f0190d94f59f",
    "llama-2-70b-chat-hf": "6f75114ea304ea91a7d1f2472c430c71f73b66bf",
    "llama-2-7b-chat-hf": "74ea84d3e8d0cd0a0d6ae146fc237009bed7f953",
    "ultralm-13b": "97cb1ba36c22e5e2bf3c1f3e45c68f7026d74ab2",
    "vicuna-33b-v1.3": "6bce90aa755fa53f8b824924ed2972bd25a0ab6b",
    "wizardlm-13b": "8895753bd67e48c7e3f538977ce52c86e854ad74",
    "wizardlm-70b": "6732ee7abb85ce855431f859135ce031ce052482",
}
FRAMES = ("arena", "alpaca")
BASE = NEW / "hidden" / "transfer"
LOCK = REPORT / "hidden" / "external_lock.json"
MODE = ("zs_base", *h.ARMS)
BASE_VERSION = "d7b9d226fb91df9de570ec0ee119f46e007f6142"
BASE_SHARDS = {
    "model-00001-of-00002.safetensors": "3dac4fcf38c3bb7cf70ce95365c95044f46a3051330776ff1c7a9085e84f7cf5",
    "model-00002-of-00002.safetensors": "2fe824bc51c088b671e855db56949868d9390af6d8859044d5359268cdaa8b9d",
}


def verify_plan():
    assert sha256_file(ROOT / "prereg/v4_hidden_external.md") == PRE


def blob(content):
    return sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def retrieve(name):
    import requests

    f = BASE / "alpaca" / (name + ".json")
    if not f.exists():
        url = f"https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/{REV}/results/{name}/model_outputs.json"
        for wait in (0, 1, 3):
            if wait:
                time.sleep(wait)
            try:
                res = requests.get(url, timeout=45)
                res.raise_for_status()
                body = res.content
                assert blob(body) == INTAKE[name]
                assert isinstance(json.loads(body), list)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(body)
                break
            except requests.RequestException:
                if wait == 3:
                    raise
    assert blob(f.read_bytes()) == INTAKE[name]
    print(name, len(load_json(f)), sha256_file(f)[:12], flush=True)


def fetch():
    verify_plan()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(retrieve, INTAKE))


def source(name):
    key = {"gpt4_0613": "gpt-4", "vicuna-33b-v1.3": "vicuna-33b"}.get(name, name)
    if key in INTAKE and key.endswith("-hf"):
        key = key[:-3]
    return re.sub(r"^(gpt-4|gpt-3\.5-turbo)-[0-9]{4}.*$", r"\1", key)


def norm(x):
    return " ".join(x.split())


def overlaps():
    import pyarrow.parquet as pq

    path = ORAL / "h4/train_prefs.parquet"
    assert sha256_file(path) == load_json(u.CARD)["train"]
    tr = set()
    for batch in pq.ParquetFile(path).iter_batches(2048, columns=["prompt"], use_threads=False):
        tr.update(hx(norm(x)) for x in batch.column(0).to_pylist())
    te = set()
    for k in h.PANELS:
        te.update(h.load_pairs(k)[2])
    previous = load_json(ORAL / "e13_panels/p2_arena_ties.json")
    return tr, te, {hx(norm(r["prompt"])) for r in previous}


def arena(train, exposures):
    path = ORAL / "pref/arena.csv"
    c = Counter()
    csv.field_size_limit(1 << 24)
    rows = []
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            c["rows"] += 1
            raw = (r["model_a"], r["model_b"])
            a, b = map(source, raw)
            if a == b or a not in exposures or b not in exposures:
                continue
            c["matched"] += 1
            try:
                triples = [json.loads(r[k]) for k in ("prompt", "response_a", "response_b")]
            except (TypeError, ValueError):
                continue
            if not all(
                isinstance(v, list) and len(v) == 1 and isinstance(v[0], str) and v[0].strip()
                for v in triples
            ):
                continue
            c["single"] += 1
            q, x, y = (v[0] for v in triples)
            if norm(x) == norm(y):
                continue
            c["distinct"] += 1
            if hx(norm(q)) in train:
                c["seen"] += 1
                continue
            votes = [int(r[k]) for k in ("winner_model_a", "winner_model_b", "winner_tie")]
            assert sum(votes) == 1 and set(votes) <= {0, 1}
            gold = votes.index(1)
            c["tie" if gold == 2 else "strict"] += 1
            c["exact"] += int(raw == (a, b))
            rows.append((q, [x, y], [a, b], gold, raw == (a, b)))
    assert c["distinct"] == 5807
    return rows, dict(c), dict(input=sha256_file(path))


def alpaca(train, exposures):
    maps = {}
    prompts = {}
    digests = {}
    counts = {}
    for key in INTAKE:
        path = BASE / "alpaca" / (key + ".json")
        assert blob(path.read_bytes()) == INTAKE[key]
        digests[key] = sha256_file(path)
        records = load_json(path)
        a = source(key)
        assert a in exposures and a not in maps
        tmp = defaultdict(set)
        for r in records:
            assert r["generator"] == key
            if not isinstance(r["instruction"], str) or not isinstance(r["output"], str):
                continue
            q, ans = r["instruction"], r["output"]
            if not norm(q) or not norm(ans):
                continue
            uid = hx(norm(q))
            prompts.setdefault(uid, q)
            tmp[uid].add(ans)
        maps[a] = {k: next(iter(v)) for k, v in tmp.items() if len(v) == 1}
        counts[a] = dict(rows=len(records), unique_nonempty=len(maps[a]))
    keep = set.intersection(*(set(x) for x in maps.values()))
    items = []
    for uid in sorted(keep - train):
        items.append((prompts[uid], [m[uid] for m in maps.values()], list(maps), -1, False))
    return (
        items,
        dict(per_source=counts, matched=len(keep), seen=len(keep & train)),
        dict(revision=REV, files=digests),
    )


def prepare(rows, exposures, test, earlier):
    """Separate naked continuations from the analyst-only comparison table."""
    docs = []
    pairs = []
    loc = {}
    groups = []
    for q, answers, names, gold, exact in rows:
        uid = hx(norm(q))
        groups.append(uid)
        assert len(answers) == len(names) and len(names) == len(set(names))
        ix = []
        for a in answers:
            idx = hx([q, a])
            if idx not in loc:
                loc[idx] = len(docs)
                docs.append(dict(q=q, a=a))
            ix.append(loc[idx])
        for i, j in combinations(range(len(answers)), 2):
            first, second = names[i], names[j]
            assert exposures[first] != exposures[second]
            pairs.append(
                dict(
                    group=uid,
                    which=[ix[i], ix[j]],
                    models=[first, second],
                    high=int(exposures[first] < exposures[second]),
                    gap=abs(exposures[first] - exposures[second]),
                    vote=gold,
                    exact=exact,
                    h4=uid in test,
                    prior=uid in earlier,
                    mention=any(u.MENTION.search(t) is not None for t in (q, answers[i], answers[j])),
                )
            )
    return docs, pairs, groups


def destination(arm, seed):
    assert (arm == "zs_base" and seed == 0) or (arm in h.ARMS and seed in h.SEEDS)
    return h.HOME / (f"zs_h4_{arm}_s{seed}" if seed else "ref_zs_base")


def model_files():
    return {
        name: sha256_file(model_path("zs") / name)
        for name in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "chat_template.jinja",
            "model.safetensors.index.json",
        )
        if (model_path("zs") / name).is_file()
    }


def adapter_digest(arm, seed):
    path = destination(arm, seed)
    summary = load_json(h.SOURCE / "summary.json")
    assert sha256_file(h.SOURCE / "summary.json") == h.E15
    checked = load_json(path / "checked.json")
    assert (
        checked["verified"] and checked["scores_sha256"] == summary["checked_score_digests"][path.name]
    )
    receipt = dict(scores=checked["scores_sha256"], receipt=sha256_file(path / "complete.json"))
    if seed:
        receipt.update(
            weights=sha256_file(path / "adapter" / "adapter_model.safetensors"),
            lora=sha256_file(path / "adapter" / "adapter_config.json"),
        )
    return receipt


def freeze():
    verify_plan()
    train, test, old = overlaps()
    summaries = {}
    group = {}
    exposure = u.exposure()
    for t, fn in zip(FRAMES, (arena, alpaca), strict=True):
        rows, c, info = fn(train, exposure)
        docs, items, groups = prepare(rows, exposure, test, old)
        assert items and docs
        group[t] = set(groups)
        summary = dict(
            census=c,
            docs=len(docs),
            units=len(groups),
            prompts=len(set(groups)),
            pairs=len(items),
            h4_test_prompts=len(group[t] & test),
            old_prompts=len(group[t] & old),
            names=sorted({m for it in items for m in it["models"]}),
            files=info,
            source=save_json(BASE / (t + "_docs.json"), docs, privacy_check=False, overwrite=True),
            keys=save_json(BASE / (t + "_pairs.json"), items, privacy_check=False, overwrite=True),
        )
        print(t, {k: v for k, v in summary.items() if k != "files"}, flush=True)
        summaries[t] = summary
    roles = [("zs_base", 0)] + [(a, s) for a in h.ARMS for s in h.SEEDS]
    print("checking 12 immutable adapters", flush=True)
    notes = dict(
        protocol=PRE,
        data=sha256_file(__file__),
        exposure=exposure,
        study=h.E15,
        identity=model_files(),
        hf_revision=BASE_VERSION,
        base_weights=BASE_SHARDS,
        common_prompts=len(set.intersection(*group.values())),
        pretrained={destination(a, s).name: adapter_digest(a, s) for a, s in roles},
        panels=summaries,
    )
    print("cross bank", notes["common_prompts"])
    if LOCK.exists():
        assert load_json(LOCK) == notes
    else:
        print("lock", save_json(LOCK, notes))


def load_frame(task, channel):
    assert task in FRAMES and channel in ("docs", "pairs")
    info = load_json(LOCK)
    assert info["protocol"] == PRE and info["data"] == sha256_file(__file__)
    rec = info["panels"][task]
    f = BASE / (task + "_" + channel + ".json")
    assert sha256_file(f) == rec["source" if channel == "docs" else "keys"]
    data = load_json(f)
    assert len(data) == rec[channel]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fetch", "freeze"))
    (fetch if parser.parse_args().phase == "fetch" else freeze)()
