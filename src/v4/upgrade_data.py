"""Enroll two complete public utility panels before opening any matched reader returns."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tiebench import hx, save_json, load_json, sha256_file
from . import ROOT, NEW, REPORT, RUN, uf_design as d, uf_external_data as e, uf_join, uf_bank as bank

PRE = "685dca8e21b76a785fc76415d36f3b34613e6cd518d0b77266533e9512d9812b"
BASE = NEW / "rotation"
LOCAL = RUN / "upgrade"
PUBLIC = REPORT / "upgrade"
LOCK = PUBLIC / "enrollment.json"
EVALUATOR = "weighted_alpaca_eval_gpt4_turbo"
MTREV = "a4b674ca573c24143824ac7f60d9173e7081e37d"
AA = {
    "gpt-3.5-turbo-0613": "5bd259e1285ab838256abf216838fa682d84ae3d",
    "gpt4_0613": "df161c8ba2509ae2d3525dd62e95ee9f5adf6bc0",
    "llama-2-13b-chat-hf": "9fa424479823df04cf4d21caa19afa83e89c4f5d",
    "llama-2-70b-chat-hf": "7502039fb3398cfc232073f1b4227ec1f174b0bc",
    "llama-2-7b-chat-hf": "ddc2d31a3a1cc3cf002cb58ac743d832da610abe",
    "vicuna-33b-v1.3": "25016a6b09586f24c8f9b5215661ae69c74f2116",
    "wizardlm-13b": "21695b0f8d76f61eb256d4481945e6bf5b4560f2",
    "wizardlm-70b": "b039db5f95aa6877f610392cbf6dfc3d500830ec",
}
MT = {
    "gpt-3.5-turbo": "c3c097c21f91e4b44a554d82e5d47516daf7e8240e13b2eca79d211afc1fdfd6",
    "gpt-4": "f65cdce00aa8567e9add118cabd34c2866291ed8f5c1d568f8da9a81d231d3e7",
    "Llama-2-13b-chat": "4eea8030aae550f94307e1fb5ad8cd4a43001f962afd171bd68df99f88c191cf",
    "Llama-2-70b-chat": "f61513e0e406bbf0044a60cb7c27e0eb995636e152690f7a8c096cff6fbdf958",
    "Llama-2-7b-chat": "a853f8e41f109988461be6b38bbc5784ca6e3b80f8c99eba1e35106f05775502",
    "vicuna-33b-v1.3": "4dbf2db582d8e9ddcc8b321c55cc40fd26487fe2a4a821e60dce10160b383f2c",
    "wizardlm-13b": "a15b5b2521fadf1a30f71e7d906aabb123f33de499129bc26eda0e8fa1aadc80",
}
TASKS = ("cal", "alpaca", "mt")
# This release and its judgments call the 33B file vicuna-33b-v1.3, but every
# model_id inside is vicuna-30b-gpt4. Verify exact judged text, retain the
# released filename alias, and repeat the analysis without this family.
MODEL_IDS = {"vicuna-33b-v1.3": "vicuna-30b-gpt4"}
MTFILES = {
    "question.jsonl": "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
    "model_judgment/gpt-4_single.jsonl": "76c55033c6b2b1cc3f62513458f84748a23352495fd42b1062a7401de5ff9bd9",
    **{f"model_answer/{name}.jsonl": v for name, v in MT.items()},
}
assert tuple(map(e.source, AA)) == d.G
assert tuple(e.source(n.lower()) for n in MT) == d.G[:7]


def file_list():
    for n, v in AA.items():
        src = f"https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/{e.REV}/results/{n}/{EVALUATOR}/annotations.json"
        yield src, BASE / "labels" / (n + ".json"), v
    for fname, v in MTFILES.items():
        src = f"https://huggingface.co/spaces/lmsys/mt-bench/resolve/{MTREV}/data/mt_bench/{fname}"
        yield src, BASE / fname, v


def verify_file(content, expected):
    digest = e.blob(content) if len(expected) == 40 else hashlib.sha256(content).hexdigest()
    assert expected == digest


def download(spec):
    import requests

    url, path, expected = spec
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                response = requests.get(url, timeout=45)
                response.raise_for_status()
                payload = response.content
                verify_file(payload, expected)
                temp = path.with_suffix(".part")
                temp.write_bytes(payload)
                os.replace(temp, path)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
    verify_file(path.read_bytes(), expected)


def prepare_files(fetch=False):
    assert sha256_file(ROOT / "prereg/v4_upgrade_returns.md") == PRE
    assert sha256_file(d.LOCK) == bank.FROZEN and sha256_file(e.LOCK) == d.us.LOCKED
    if fetch:
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(download, file_list()))
    stamps = {}
    for _, p, v in file_list():
        content = p.read_bytes()
        verify_file(content, v)
        stamps[str(p.relative_to(BASE))] = hashlib.sha256(content).hexdigest()
    return dict(
        source=sha256_file(__file__),
        prereg=PRE,
        labels=stamps,
        mt=MTREV,
        alpaca=e.REV,
        split=bank.FROZEN,
        external=d.us.LOCKED,
    )


def common_score(p):
    if type(p) not in (float, int) or not np.isfinite(p):
        return None
    if p == 0:
        return 50.0
    if not 1 <= p <= 2:
        return None
    return 100.0 * (p - 1)


def mentions(q, a):
    return bool(uf_join.MENTION.search(q) or uf_join.MENTION.search(a))


def aa_table():
    docs = e.load_frame("alpaca", "docs")
    groups = {}
    for z in e.load_frame("alpaca", "pairs"):
        m = groups.setdefault(z["group"], {})
        for name, idx in zip(z["models"], z["which"], strict=True):
            assert m.setdefault(name, idx) == idx
    assert len(groups) == 796 and all(set(d.G) <= set(x) for x in groups.values())
    return docs, {k: [idx[n] for n in d.G] for k, idx in groups.items()}


def gather_aa():
    cal, test = d.calibration()
    assert not set(cal) & set(test) and len(cal) == 397 and len(test) == 398
    assert hx([cal, test]) == load_json(d.LOCK)["split"]
    docs, idx = aa_table()
    matched = defaultdict(dict)
    report = {}
    for name in AA:
        labels = load_json(BASE / "labels" / (name + ".json"))
        count = Counter(rows=len(labels))
        tmp = defaultdict(set)
        for row in labels:
            p = row["instruction"]
            assert isinstance(p, str)
            group = hx(e.norm(p))
            if group not in idx:
                count["outside"] += 1
                continue
            assert (
                row["generator_1"] == "gpt4_1106_preview"
                and row["generator_2"] == name
                and row["annotator"] == EVALUATOR
            )
            doc = docs[idx[group][d.G.index(e.source(name))]]
            if doc["q"] != p or doc["a"] != row["output_2"]:
                count["not_exact"] += 1
                continue
            score = common_score(row["preference"])
            if score is None:
                count["invalid"] += 1
                continue
            ref = row["output_1"]
            assert isinstance(ref, str) and ref.strip()
            item = (hx(ref), score)
            count["duplicated"] += int(item in tmp[group])
            tmp[group].add(item)
        for k, x in tmp.items():
            if len(x) != 1:
                count["multi"] += 1
            else:
                matched[k][name] = next(iter(x))
                count["matched"] += 1
        report[name] = dict(count)
    enrolled = {}
    for task, split in (("cal", cal), ("alpaca", test)):
        tally = Counter(start=len(split))
        rows = []
        for k in split:
            z = matched[k]
            if len(z) != len(AA):
                tally["incomplete"] += 1
                continue
            if len({v[0] for v in z.values()}) != 1:
                tally["inconsistent_reference"] += 1
                continue
            doc = [docs[j] for j in idx[k]]
            assert len({v["q"] for v in doc}) == 1
            rows.append(
                dict(
                    group=k,
                    ids=idx[k],
                    utility=[z[n][1] for n in AA],
                    words=[len(v["a"].split()) for v in doc],
                    mention=[mentions(v["q"], v["a"]) for v in doc],
                )
            )
            tally["kept"] += 1
        enrolled[task] = rows
        report[task] = dict(tally)
    return enrolled, report, set(idx)


def lines(f):
    return [json.loads(line) for line in (BASE / f).read_bytes().splitlines() if line.strip()]


def gather_mt(train, alpaca):
    questions = {r["question_id"]: r for r in lines("question.jsonl")}
    assert len(questions) == 80
    table = {}
    count = Counter(start=len(questions))
    for name in MT:
        for row in lines(f"model_answer/{name}.jsonl"):
            assert row["model_id"] == MODEL_IDS.get(name, name) and row["question_id"] in questions
            seq = next(k for k in row["choices"] if k["index"] == 0)
            key = (row["question_id"], name)
            assert key not in table
            table[key] = seq["turns"][0]
    grades = defaultdict(set)
    for z in lines("model_judgment/gpt-4_single.jsonl"):
        if z["turn"] != 1 or z["model"] not in MT:
            continue
        key = (z["question_id"], z["model"])
        assert key in table and z["judge"][0] == "gpt-4"
        x = questions[key[0]]["turns"][0]
        y = table[key]
        if not x.strip() or not y.strip():
            count["empty"] += 1
            continue
        if x.strip() not in z["user_prompt"] or y.strip() not in z["user_prompt"]:
            count["text_mismatch"] += 1
            continue
        v = z["score"]
        if type(v) not in (int, float) or not 1 <= v <= 10:
            count["invalid"] += 1
            continue
        count["duplicate"] += int(v in grades[key])
        grades[key].add(v)
    count["multiple"] = sum(len(x) > 1 for x in grades.values())
    rows = []
    docs = []
    for i, q in sorted(questions.items()):
        t = q["turns"][0]
        group = hx(e.norm(t))
        if group in train:
            count["trained"] += 1
            continue
        if group in alpaca:
            count["overlap_aa"] += 1
            continue
        if any(len(grades[i, n]) != 1 for n in MT):
            count["incomplete"] += 1
            continue
        answers = [table[i, n] for n in MT]
        rows.append(
            dict(
                group=group,
                ids=list(range(len(docs), len(docs) + len(MT))),
                utility=[next(iter(grades[i, n])) for n in MT],
                category=q["category"],
                words=[len(a.split()) for a in answers],
                mention=[mentions(t, a) for a in answers],
            )
        )
        docs.extend(dict(q=t, a=a) for a in answers)
        count["kept"] += 1
    assert len({z["group"] for z in rows}) == len(rows)
    return rows, docs, dict(count)


def freeze():
    cfg = prepare_files()
    tasks, sizes, bank_ids = gather_aa()
    train = e.overlaps()[0]
    tasks["mt"], docs, sizes["mt"] = gather_mt(train, bank_ids)
    print(sizes)
    sets = {}
    for tag, rows in tasks.items():
        assert rows and not {z["group"] for z in rows} & train
        sets[tag] = dict(count=len(rows), source=hx(rows), ids=hx([z["group"] for z in rows]))
    record = dict(
        config=cfg,
        sizes=sizes,
        panels=sets,
        documents=hx(docs),
        generators=list(d.G),
        mt_internal_names=MODEL_IDS,
    )
    if LOCK.is_file():
        assert load_json(LOCK) == record
    else:
        for k, x in list(tasks.items()) + [("docs", docs)]:
            p = LOCAL / (k + ".json")
            if p.is_file():
                assert load_json(p) == x
            else:
                save_json(p, x, privacy_check=False)
        save_json(LOCK, record)
    print("Locked", sha256_file(LOCK))


@lru_cache(maxsize=4)
def read(tag):
    assert tag in (*TASKS, "docs")
    x = load_json(LOCK)
    assert x["config"]["source"] == sha256_file(__file__) and x["config"]["prereg"] == PRE
    assert sha256_file(ROOT / "prereg/v4_upgrade_returns.md") == PRE
    rows = load_json(LOCAL / (tag + ".json"))
    assert hx(rows) == (x["documents"] if tag == "docs" else x["panels"][tag]["source"])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fetch", "freeze"))
    if p.parse_args().command == "fetch":
        print(hx(prepare_files(True)))
    else:
        freeze()
