"""Tests at solver parity, including a pair of real SQL services."""

import argparse
from collections import Counter
import itertools
import random
import time
import numpy as np
from tiebench import load_json, save_json, hx, git_head_sha, sha256_file
from . import ARCHIVE, REPORT, ROOT, RUN, ORAL
from .banks import Panel, load_panel
from .published import panel as public
from .math_data import normalize
from .report_pair import runpath
from .crosswork import messages

PRE = "7d0950c878109d2308db27ef6d0de7c228290a7df17eb197d00db9ced04d99fe"
MANIFEST = REPORT / "parity" / "enrollment.json"
BASE = RUN / "parity"
DOMAINS = ("bird", "spider")
LEFT = ("phi14", "gemma412", "o37", "q314")
RIGHT = "qwen3"
TRAIN = ("qwen3", "o37")
PRIMARY = {"bird": ("phi14", "gemma412"), "spider": ("gemma412", "o37")}
ARMS = ("A", "B", "equal", "random")
PAIR_SEEDS = (140201, 140202, 140203)
JOINT_SEEDS = (141101, 141102, 141103)


def spider_fit():
    root = ARCHIVE / "results/program"
    early = root / "1193"
    later = root / "1194"
    for base in (early, later):
        a, b = [load_json(base / (s + ".json")) for s in ("index", "checked")]
        assert a.pop("job") != b.pop("job") and a == b
    public = load_json(early / "public.json")
    hashes = {}
    for base, k in [(early, "public"), (later, "advice")]:
        key = "data" if base == early else "files"
        hashes[k] = sha256_file(base / (k + ".json"))
        assert hashes[k] == load_json(base / "index.json")[key][k + ".json"]
    hashes["primary"] = sha256_file(early / "checked.json")
    hashes["secondary"] = sha256_file(later / "checked.json")
    all_proposals = load_json(later / "advice.json")
    goals = public["goals"]
    fit = [g for g in goals if g["pool"] == "fit"]
    assert len(fit) == 1990 and not set(v["id"] for v in fit) & set(
        v["id"] for v in goals if v["pool"] != "fit"
    )
    rows = [dict(id=g["id"], db_id=g["db"], question=g["q"], evidence="") for g in fit]
    ok = {}
    feasible = {}
    grades = {}
    texts = {}
    for m in TRAIN:
        entry = a["metadata"][m]
        folder = early / entry["job"]
        assert sha256_file(folder / "scores.json") == entry["receipt"]
        score = load_json(folder / "scores.json")
        assert score["source"] == entry["check"] == sha256_file(folder / "checked.json")
        receipt = load_json(folder / "checked.json")
        assert receipt["job"] != receipt["verifier"] and receipt["args"][0] == m
        assert sha256_file(folder / "complete.json") == receipt["receipt"]
        assert score["grades"] == sha256_file(folder / "grades.json")
        hashes[m] = score["grades"]
        grade = load_json(folder / "grades.json")["draft"]
        assert [g["id"] for g in grade] == [v["id"] for v in goals]
        grades[m] = [g for i, g in enumerate(grade) if goals[i]["pool"] == "fit"]
        ok[m] = np.array([int(g["success"]) for g in grades[m]])
        feasible[m] = np.array([int(g["valid"]) for g in grades[m]])
        assert np.all(ok[m] <= feasible[m])
        texts[m] = [all_proposals[m][g["id"]] for g in fit]
    return Panel(
        rows, grades, hashes, np.array([r["db_id"] for r in rows]), ok, feasible, texts
    ), public["catalog"]


def input_banks():
    assert sha256_file(ROOT / "prereg/v4_parity.md") == PRE
    data = {t: public(t, (*LEFT, RIGHT)) for t in DOMAINS}
    counts = {t: {k: int(v.sum()) for k, v in p.ok.items()} for t, p in data.items()}
    assert counts["bird"] == {"phi14": 666, "qwen3": 667, "gemma412": 781, "o37": 309, "q314": 733}
    assert counts["spider"] == {"phi14": 763, "qwen3": 784, "gemma412": 784, "o37": 575, "q314": 794}
    return data


def training(banks):
    spider, schema = spider_fit()
    train = {"bird": load_panel("bird", "train", TRAIN), "spider": spider}
    schemas = {"bird": load_json(ORAL / "e23_c2/sql_schemas.json"), "spider": schema}
    held = {
        normalize(r["question"].partition("\nEvidence\n")[0]) for b in banks.values() for r in b.rows
    }
    db = set().union(*(set(v.cluster) for v in banks.values()))
    choices = {}
    details = {}
    for t, p in train.items():
        options = [[], [], []]
        questions = set()
        skipped = Counter()
        for i, r in enumerate(p.rows):
            stem = normalize(r["question"])
            if stem in held or r["db_id"] in db:
                skipped["overlap"] += 1
                continue
            x, y = [p.proposals[m][i].strip() for m in TRAIN]
            if x == y:
                skipped["duplicates"] += 1
                continue
            a, b = [int(p.ok[m][i]) for m in TRAIN]
            if not a and not b:
                skipped["neither"] += 1
                continue
            if not stem or stem in questions:
                skipped["repeated"] += 1
                continue
            questions.add(stem)
            options[2 if a and b else int(b)].append(i)
        choices[t] = options
        details[t] = dict(
            n=len(p.rows),
            sources=p.hashes,
            schema=hx(schemas[t]),
            eligible=list(map(len, options)),
            excluded=dict(skipped),
            database_overlap=len(set(p.cluster) & db),
            question_overlap=sum(normalize(v["question"]) in held for v in p.rows),
        )
        assert all(len(y) >= n for y, n in zip(options, (44, 44, 112)))
    return train, schemas, choices, details


def enroll():
    banks = input_banks()
    _, _, _, tr = training(banks)
    result = dict(design=PRE, fit=tr, public={})
    for t, p in banks.items():
        result["public"][t] = dict(
            sources=p.hashes,
            solved={m: int(y.sum()) for m, y in p.ok.items()},
            n=len(p.rows),
            clusters=len(set(p.cluster)),
            ids=hx([r["id"] for r in p.rows]),
        )
    if MANIFEST.is_file():
        assert load_json(MANIFEST) == result
    else:
        save_json(MANIFEST, result)
    print(sha256_file(MANIFEST))
    for t in DOMAINS:
        print(
            t,
            result["public"][t]["solved"],
            tr[t]["eligible"],
            tr[t]["database_overlap"],
            tr[t]["question_overlap"],
        )


def plan(seed):
    rng = random.Random(seed + 141)
    bits = [0, 1] * 56
    rng.shuffle(bits)
    common = [(c, i) for c, n in enumerate((44, 44, 112)) for i in range(n)]
    rng.shuffle(common)
    return common, bits


def training_rows(banks, reader, arm, seed, tok):
    from .choice import encode, Example
    from .paired import render, stem

    assert arm in ARMS and seed in JOINT_SEEDS
    train, schemas, options, proof = training(banks)
    assert proof == load_json(MANIFEST)["fit"]
    orders, bits = plan(seed)
    paired = {}
    for t, p in train.items():
        for k, limit in enumerate((44, 44, 112)):
            chosen = 0
            for i in sorted(options[t][k], key=lambda j: hx(["parity", seed, t, p.rows[j]["id"]])):
                prompt = stem("bird", p.rows[i], schemas[t])
                pair = []
                for j, names in enumerate((TRAIN, TRAIN[::-1])):
                    valid = tuple(l for l, x in enumerate(names) if p.ok[x][i])
                    text = render(prompt, [p.proposals[m][i] for m in names], 0)
                    ids = encode(tok, reader, text, prefix="")
                    pair.append(Example(f"{t}-{p.rows[i]['id']}-{j}", ids, 2, valid))
                if max(len(e.prompt) for e in pair) > 3584:
                    continue
                paired[t, k, chosen] = pair
                chosen += 1
                if chosen == limit:
                    break
            assert chosen == limit, (t, k, chosen)
    rows = []
    check = []
    for k, i in orders:
        for t in DOMAINS:
            examples = paired[t, k, i]
            credit = 0.0
            for j, e in enumerate(examples):
                if len(e.valid) == 1:
                    p0 = float(0 in e.valid)
                else:
                    v = {"A": 1.0, "B": 0.0, "equal": 0.5, "random": float(bits[i])}[arm]
                    p0 = v if t == "bird" else 1 - v
                e.credit = (p0, 1 - p0)
                credit += e.credit[j]
                rows.append(e)
            assert credit == (2.0, 0.0, 1.0)[k]
            check.append([examples[0].uid, credit])
        assert sum(r.credit[0] for r in rows[-4:]) == 2
    assert len(rows) == 800
    return rows, dict(
        matches=hx(check), questions=400, blocks=100, selection=hx(orders), data=sha256_file(MANIFEST)
    )


def location(mode, task, reader, arm, seed):
    return BASE / mode / f"{task}_{reader}_{arm}_{seed}"


def reused(reader, arm, seed):
    assert seed in PAIR_SEEDS and arm in ("A", "B", "equal")
    d = runpath("pilot", "bird", reader, arm, seed)
    c = d / "complete.json" if (d / "complete.json").is_file() else d / "recovered.json"
    info = load_json(c)
    assert info["args"]["reader"] == reader and info["args"]["task"] == "bird"
    assert info["args"]["arm"] == arm and info["args"]["seed"] == seed
    assert info["stats"]["adapter"] == sha256_file(d / "adapter/adapter_model.safetensors")
    assert info["sha"] == sha256_file(d / "scores.json")
    return d / "adapter", dict(stamp=sha256_file(c), original=c.name, weight=info["stats"]["adapter"])


def run(mode, task, reader, arm, seed):
    import torch
    from .choice import load_reader, train, encode, Example, infer
    from .paired import render

    root = location(mode, task, reader, arm, seed)
    assert not (root / "complete.json").exists()
    assert (mode == "joint") == (task == "both")
    config = dict(
        mode=mode, task=task, reader=reader, arm=arm, seed=seed, enrollment=sha256_file(MANIFEST)
    )
    banks = input_banks()
    for t, p in banks.items():
        assert load_json(MANIFEST)["public"][t]["sources"] == p.hashes
    stage = root / "training.json"
    if mode == "format":
        adapter, meta = reused(reader, arm, seed)
        desc = dict(config=config, from_format=meta)
        if stage.exists():
            assert load_json(stage) == desc
        else:
            save_json(stage, desc)
        model, tok = load_reader(reader, adapter)
    elif stage.exists():
        record = load_json(stage)
        assert record["config"] == config and record["stats"]["adapter"] == sha256_file(
            root / "adapter/adapter_model.safetensors"
        )
        model, tok = load_reader(reader, root / "adapter")
    else:
        model, tok = load_reader(reader)
        rows, fit = training_rows(banks, reader, arm, seed, tok)
        model, stats = train(model, tok, rows, seed, adapter=root / "adapter")
        save_json(stage, dict(config=config, fit=fit, stats=stats, head=git_head_sha()))
    mark = sha256_file(stage)
    files = {}
    for t in DOMAINS if mode == "joint" else [task]:
        p = banks[t]
        stems = messages("public_bird" if t == "bird" else "spider", p)
        models = LEFT if mode == "format" else ("phi14", "o37")
        for m, s, c in itertools.product(models, (0, 1), range(2 if mode == "format" else 1)):
            name = f"{t}_{m}_{s}_{c}"
            file = root / (name + ".json")
            rows = []
            pair = (m, RIGHT) if s == 0 else (RIGHT, m)
            for i, v in enumerate(p.rows):
                text = render(stems[i], [p.proposals[x][i] for x in pair], c)
                ids = encode(tok, reader, text, prefix="")
                valid = tuple(j for j, k in enumerate(pair) if p.ok[k][i])
                rows.append(Example(str(v["id"]), ids, 2, valid))
            meta = dict(
                mark=mark,
                tokens=sum(len(r.prompt) for r in rows),
                ids=hx([r.uid for r in rows]),
                inputs=hx([hx(r.prompt) for r in rows]),
                longest=max(len(r.prompt) for r in rows),
            )
            assert meta["longest"] <= 16384
            if file.exists():
                assert load_json(file)["meta"] == meta
            else:
                print("view", name, meta["tokens"], meta["longest"])
                start = time.monotonic()
                scores = infer(model, tok, rows, bs=24, tokens=22528)
                save_json(
                    file,
                    dict(
                        meta=meta,
                        scores=scores,
                        device=torch.cuda.get_device_name(),
                        seconds=time.monotonic() - start,
                    ),
                )
            files[name] = sha256_file(file)
    save_json(root / "complete.json", dict(mark=mark, config=config, files=files, head=git_head_sha()))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("enroll", "format", "joint"))
    a.add_argument("task", choices=(*DOMAINS, "both"), nargs="?")
    a.add_argument("reader", nargs="?")
    a.add_argument("arm", choices=ARMS, nargs="?")
    a.add_argument("seed", type=int, nargs="?")
    args = a.parse_args()
    if args.mode == "enroll":
        enroll()
    else:
        run(**vars(args))
