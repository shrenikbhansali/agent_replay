"""Public tests for uniform answer permutations. Input identities are fixed before grades."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import argparse
from math import factorial
from pathlib import Path
import re
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file

from . import ARCHIVE, NEW, REPORT, ROOT, RUN

HASH = "b429247eb9374124ffa80bda77339b55cba3494585dc96eff81912572395143f"
PLAN = ROOT / "prereg/v4_answer_order.md"
BASE = REPORT / "answer_order"
INVENTORY = BASE / "inventory.json"
HIDDEN = NEW / "answer_order"
RESULTS = RUN / "answer_order"
PRIMARY = ("o37", "qwen3", "q314", "ms24", "gr8", "o332")
MODELS = PRIMARY + ("q257", "q2514", "phi14", "gemma412")
SETS = {
    "arc": ("ARC-Challenge/test-", 1172),
    "openbook": ("main/test-", 500),
    "mmlu": ("all/test-", 14042),
    "csqa": ("data/validation-", 1221),
}
SPLITS = ("core", "common", "rest0", "rest1", "rest2", "rest3")
LETTERS = "ABCDE"
INSTRUCTION = "Answer with only the letter of the correct option."
FLAGS = (
    r"(?i:\b(?:all|none|both|neither|either|any|one|two|three|four|every)\b.{0,45}\b(?:above|below|preceding|following|previous|foregoing)\b)",
    r"\b[A-E]\s*(?:,|;|&|/|(?i:and|or|nor))\s*[A-E]\b",
    r"[\(\[]\s*[A-E]\s*[\)\]]",
    r"(?i:\b(?:option|answer|choice|letter|alternative|statement)s?\s+(?:number\s+)?)[A-E]\b",
    r"(?i:\b(?:first|second|third|fourth|fifth|last)\s+(?:answer|option|choice|alternative)s?\b)",
)
FLAG = tuple(re.compile(x) for x in FLAGS)


def extract(task, sample):
    if task == "mmlu":
        q = sample["question"]
        c = sample["choices"]
        i = sample["answer"]
        assert len(c) == 4
    else:
        q = sample["question_stem" if task == "openbook" else "question"]
        bundle = sample["choices"]
        c = bundle["text"]
        names = bundle["label"]
        assert len(names) == len(set(names)) == len(c)
        i = names.index(sample["answerKey"])
    assert type(q) is str and q.strip() and all(type(v) is str for v in c)
    assert type(i) is int and 0 <= i < len(c) and 3 <= len(c) <= 5
    opts = [x.strip() for x in c]
    clean = [" ".join(x.casefold().split()) for x in opts]
    section = [q.strip(), *opts]
    sensitive = any(p.search(" ".join(s.split())) for p in FLAG for s in section)
    return (
        q.strip(),
        opts,
        i,
        bool(sensitive),
        len(set(clean)) != len(opts),
        "" in opts,
    )


def read(task):
    import pyarrow.parquet as pq

    prefix, n = SETS[task]
    pin = ROOT / "env" / f"qa_{task}.json"
    info = load_json(pin)
    (key,) = [
        k for k in info["files"] if k.startswith(prefix) and k.endswith(".parquet")
    ]
    f = ARCHIVE / "external/qa" / task / key
    digest = sha256_file(f)
    assert digest == info["files"][key]["sha256"] and sha256_file(PLAN) == HASH
    raw = pq.ParquetFile(f).read(use_threads=False).to_pylist()
    assert len(raw) == n
    subjects = defaultdict(list)
    for i, v in enumerate(raw):
        subjects[v.get("subject", "other")].append(i)
    if task == "mmlu":
        assert len(subjects) == 57 and min(map(len, subjects.values())) >= 25
    elif task in ("arc", "csqa", "openbook"):
        assert len({v["id"] for v in raw}) == n
    flat = [extract(task, s) for s in raw]
    ref = dict(
        config=sha256_file(pin),
        source=digest,
        repo=info["repo"],
        revision=info["revision"],
        payload=hx(flat),
    )
    return flat, subjects, ref


def pick(subjects):
    def ticket(i):
        return sha256(("v4-20261228/" + str(i)).encode("ascii")).hexdigest()

    selection = sorted(i for v in subjects.values() for i in sorted(v, key=ticket)[:25])
    assert len(set(selection)) == len(selection) == 1425
    return selection


def use(task, part, subjects, n):
    if task != "mmlu":
        return list(range(n))
    ids = pick(subjects)
    if part == "core":
        return ids
    assert part.startswith("rest")
    return sorted(set(range(n)) - set(ids))[int(part[-1]) :: 4]


def tasks(part):
    assert part in SPLITS
    if part == "core":
        return ["arc", "openbook", "mmlu"]
    if part == "common":
        return ["csqa"]
    return ["mmlu"]


def select(part):
    return [
        (k, i, z[i])
        for k in tasks(part)
        for z, s, _ in [read(k)]
        for i in use(k, part, s, len(z))
    ]


def details(items):
    tallies = Counter(len(v[1]) for _, _, v in items)
    return dict(
        items=len(items),
        digest=hx(items),
        sizes={str(k): v for k, v in sorted(tallies.items())},
        permutations=sum(n * factorial(k) for k, n in tallies.items()),
        keys=[sum(v[2] == j for _, _, v in items) for j in range(5)],
        positional=sum(v[3] for _, _, v in items),
        duplicates=sum(v[4] for _, _, v in items),
        empty=sum(v[5] for _, _, v in items),
        clean=sum(not any(v[3:]) for _, _, v in items),
    )


def record(path, result, check):
    if not check and not path.is_file():
        save_json(path, result)
    assert result == load_json(path), path


def inventory(check):
    all_sets = {}
    split = {}
    raw = {t: read(t) for t in SETS}
    covered = defaultdict(list)
    for part in SPLITS:
        rows = []
        per = {}
        for t in tasks(part):
            flat, subs, ref = raw[t]
            subset = use(t, part, subs, len(flat))
            covered[t].extend(subset)
            block = [(t, i, flat[i]) for i in subset]
            per[t] = details(block)
            rows.extend(block)
        split[part] = dict(all=details(rows), per_task=per)
    for k, (flat, subjects, ref) in raw.items():
        assert sorted(covered[k]) == list(range(len(flat)))
        all_sets[k] = dict(
            source=ref, total=details([(k, i, z) for i, z in enumerate(flat)])
        )
    out = dict(
        protocol=HASH,
        models={k: sha256_file(ROOT / "env" / (k + ".json")) for k in MODELS},
        filter=hx(FLAGS),
        implementation=sha256_file(Path(__file__)),
        data=all_sets,
        sets=split,
    )
    record(INVENTORY, out, check)
    print({k: x["all"]["permutations"] for k, x in split.items()})
    print({k: x["total"] for k, x in all_sets.items()})


def prompts(items):
    for _, _, (question, options, *_) in items:
        prefix = INSTRUCTION + "\n" + question + "\n"
        for order in permutations(range(len(options))):
            yield prefix + "\n".join(
                f"{LETTERS[j]}. {options[i]}" for j, i in enumerate(order)
            )


def labels(items):
    for _, _, (_, options, correct, *_) in items:
        for order in permutations(range(len(options))):
            yield len(options), order.index(correct)


def indices(items):
    flat = np.asarray(list(labels(items)), dtype=np.int16)
    width = [factorial(len(row[1])) for _, _, row in items]
    assert sum(width) == len(flat)
    first = np.r_[0, np.cumsum(width)[:-1]]
    assert flat[first, 1].tolist() == [r[2] for _, _, r in items]
    # Exactly (K-1)! instances per position for each question.
    end = first + width
    for i, stop in zip(first, end, strict=True):
        block = flat[i:stop]
        k = int(block[0, 0])
        assert np.array_equal(np.bincount(block[:, 1]), np.full(k, factorial(k - 1)))
    return flat, first


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    inventory(a.check)
