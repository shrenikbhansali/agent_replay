"""Pin and normalize three public multiple-choice evaluation files without exposing the keys."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.request

from bxproof import ROOT, freeze, load, sha

DATA = ROOT/"external/cl-data/mc1224"
OUT = ROOT/"results/program/1224"
PLAN = ROOT/"notes/1224_pre.md"
OPEN = DATA/"questions.json"
KEY = DATA/"keys.json"
INDEX = OUT/"inventory.json"
CHECK = OUT/"verified.json"

CONFIG = {
    "arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
            "ARC-Challenge/test-00000-of-00001.parquet", 1172, 203808,
            "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
    "csqa": ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155",
             "data/validation-00000-of-00001.parquet", 1221, 160240,
             "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660"),
    "pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be",
            "data/test-00000-of-00001.parquet", 12032, 4144185,
            "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8")
}
N = {k: v[3] for k, v in CONFIG.items()}


def url(env):
    repo, rev, suffix = CONFIG[env][:3]
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{suffix}"


def path(env):
    return DATA/(env+".parquet")


def hx(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def pins():
    return {str(f.relative_to(ROOT)): sha(f) for f in (PLAN, Path(__file__), ROOT/"src/bxproof.py")}


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    for k, values in CONFIG.items():
        size, digest = values[-2:]
        if not path(k).exists():
            with urllib.request.urlopen(url(k), timeout=70) as z:
                raw = z.read(size+10)
            assert len(raw) == size and hashlib.sha256(raw).hexdigest() == digest
            with path(k).open("xb") as f:
                f.write(raw)
        assert sha(path(k)) == digest
        print(k, size, digest, flush=True)


def normalize(x):
    return " ".join(re.findall(r"\w+", x.casefold()))


def letters(block):
    # Conservative sensitivity flag for a reference to a lettered answer.
    return int(bool(re.search(
        r"(?:\b(?:options?|choices?|answers?|[Bb]oth|[Ee]ither|[Nn]either)\s*[\[(]?[A-J]\b"
        r"|\b[A-J]\s+(?:and|or|nor|&)\s+[A-J]\b|[\[(][A-J][)\]])", block)))


def build():
    import pyarrow
    import pyarrow.parquet as pq
    public, keys, inventory, sets = {}, {}, {}, {}
    for env, spec in CONFIG.items():
        assert sha(path(env)) == spec[-1]
        rows = pq.read_table(path(env), use_threads=False).to_pylist()
        assert len(rows) == N[env]
        tasks, answers, index, subjects, flags, ids, texts = [], [], [], [], [], [], []
        short, removed, shifted = [], 0, 0
        for j, row in enumerate(rows):
            question = row["question"]
            assert isinstance(question, str) and question.strip()
            if env == "pro":
                old = row["options"]
                literal = ord(row["answer"])-ord("A")
                assert literal == row["answer_index"] and 0 <= literal < len(old)
                keep = [i for i, opt in enumerate(old) if opt != "N/A"]
                assert literal in keep
                position = keep.index(literal)
                removed += len(old)-len(keep)
                shifted += int(position != literal)
                opts = [old[i] for i in keep]
                assert opts[position] == old[literal]
                ident, subject = row["question_id"], row["category"]
            else:
                choices = row["choices"]
                labels, opts = choices["label"], choices["text"]
                assert len(set(labels)) == len(labels) == len(opts)
                position = labels.index(row["answerKey"])
                ident, subject = row["id"], env
            assert 2 <= len(opts) <= 10 and 0 <= position < len(opts), (env, j, len(opts), position)
            assert all(isinstance(v, str) for v in opts)
            if any(not v.strip() for v in opts):
                short.append(j)
            block = "\n".join([question, *opts])
            flags.append(letters(block))
            subjects.append(subject)
            ids.append(ident)
            texts.append(normalize(question))
            index.append(len(opts))
            tasks.append(dict(question=question, options=opts))
            answers.append(position)
        group = {name: i for i, name in enumerate(sorted(set(subjects)))}
        public[env], keys[env] = tasks, answers
        sets[env] = set(texts)
        inventory[env] = dict(n=len(tasks), source=url(env), sha256=sha(path(env)), ids=hx(ids),
            label=hx(answers), prompts=hx(tasks), distinct_ids=len(set(ids)), distinct_questions=len(sets[env]),
            has_empty=len(short), duplicate_options=sum(len(set(q["options"])) < len(q["options"]) for q in tasks),
            size={str(k): v for k, v in Counter(index).items()}, removed=removed, shifted=shifted,
            references=flags, subjects=sorted(group), group=[group[s] for s in subjects])
        print(env, len(tasks), "subjects", len(group), "distinct ID, Q", len(set(ids)), len(sets[env]),
              "choices", dict(Counter(index)), "removed", removed, "shifted", shifted, "empty", len(short),
              "letter references", sum(flags), flush=True)
    overlap = {k+"/"+j: len(sets[k] & sets[j]) for k in sets for j in sets if k < j}
    print("overlap", overlap, flush=True)
    assert len(inventory["pro"]["subjects"]) == 14
    return public, keys, dict(data=inventory, collision=overlap, version=pyarrow.__version__, pins=pins())


def enroll(check):
    fields, keys, data = build()
    job = os.environ["SLURM_JOB_ID"]
    if check:
        before = load(INDEX)
        assert data == before["details"] and job != before["job"]
        assert fields == load(OPEN) and keys == load(KEY)
        assert sha(OPEN) == before["public"] and sha(KEY) == before["secret"]
        freeze(CHECK, dict(job=job, receipt=sha(INDEX), original=before["job"]))
    else:
        freeze(OPEN, fields)
        freeze(KEY, keys)
        freeze(INDEX, dict(job=job, details=data, public=sha(OPEN), secret=sha(KEY)))


def record():
    before, check = load(INDEX), load(CHECK)
    assert sha(INDEX) == check["receipt"] and before["job"] == check["original"] != check["job"]
    assert before["details"]["pins"] == pins()
    return before


def questions():
    before = record()
    assert sha(OPEN) == before["public"]
    prompts = load(OPEN)
    for env, tasks in prompts.items():
        assert len(tasks) == N[env] and hx(tasks) == before["details"]["data"][env]["prompts"]
        assert all(set(q) == {"question", "options"} for q in tasks)
    return prompts


def keys():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    before = record()
    assert sha(KEY) == before["secret"]
    gold = load(KEY)
    for env, arr in gold.items():
        assert len(arr) == N[env] and hx(arr) == before["details"]["data"][env]["label"]
    return gold


if __name__ == "__main__":
    os.umask(0o077)
    action = sys.argv[1]
    if action == "fetch":
        fetch()
    elif action in ("enroll", "check"):
        enroll(action == "check")
    else:
        raise ValueError(action)
