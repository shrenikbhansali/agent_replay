"""Additional academic tasks fixed before testing an answer-only rule. Standalone process."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import permutations
from math import factorial
from unittest.mock import patch
import numpy as np
from tiebench import load_json, sha256_file, hx
from . import ROOT, REPORT, NEW, RUN
from . import (
    order_bench as o,
    order_inputs as d,
    order_panels as panels,
    order_replication as alt,
    order_score,
    answer_identity,
)

PLAN = ROOT / "prereg/v4_three_draws.md"
PIN = "78f8daaf328b31f6d8cdf98b0a0326a85b129ec258a14baffee6d0416aae9ea8"
SOURCES = {
    "easy": ("arc", "ARC-Easy/test", 2376, 2376),
    "sciq": ("sciq", "data/test", 1000, 1000),
    "race": ("race", "middle/test", 1436, 1436),
    "hellaswag": ("hellaswag", "data/validation", 10042, 1500),
}
BASE = REPORT / "answer_fresh"
HIDDEN = NEW / "answer_fresh"
STORED = RUN / "answer_fresh"
SETS = {k: (v[1], v[3]) for k, v in SOURCES.items()}


def ticket(s):
    return sha256(s.encode("ascii")).digest()


def indices(name):
    repo, subset, n, take = SOURCES[name]
    if n == take:
        return list(range(n))
    assert name == "hellaswag"
    return sorted(
        sorted(range(n), key=lambda i: ticket(f"three-draws-v1/hellaswag/{i}"))[:take]
    )


def questions(name):
    import pyarrow.parquet as pq

    assert sha256_file(PLAN) == PIN
    repo, prefix, count, n = SOURCES[name]
    pin = ROOT / "env" / f"qa_{repo}.json"
    info = load_json(pin)
    (key,) = [
        k for k in info["files"] if k.startswith(prefix) and k.endswith(".parquet")
    ]
    f = o.ARCHIVE / "external/qa" / repo / key
    sig = sha256_file(f)
    assert sig == info["files"][key]["sha256"]
    raw = pq.ParquetFile(f).read(use_threads=False).to_pylist()
    assert len(raw) == count
    selected = indices(name)
    assert len(set(selected)) == len(selected) == n
    return [(i, raw[i]) for i in selected], dict(
        source=sig,
        config=sha256_file(pin),
        repo=info["repo"],
        revision=info["revision"],
        indices=hx(selected),
    )


def parts(name, i, r):
    if name == "easy":
        return o.extract("arc", r)
    if name == "sciq":
        labels = ["correct_answer", "distractor1", "distractor2", "distractor3"]
        order = sorted(range(4), key=lambda j: ticket(f"three-draws-v1/sciq/{i}/{j}"))
        body = r["question"]
        a = [r[labels[j]] for j in order]
        key = order.index(0)
    elif name == "race":
        body = r["article"].strip() + "\n\n" + r["question"].strip()
        a = r["options"]
        key = "ABCD".index(r["answer"])
    else:
        assert name == "hellaswag"
        body = r["ctx"].strip() + "\nChoose the most plausible continuation."
        a = r["endings"]
        key = int(r["label"])
    return o.extract("mmlu", {"question": body, "choices": a, "answer": key})


def read(name):
    rows, info = questions(name)
    data = [parts(name, i, r) for i, r in rows]
    info["payload"] = hx(data)
    return data, {"other": list(range(len(data)))}, info


def verify(name, records):
    rows, _ = questions(name)
    gold = []
    fixed = []
    for j, ((i, r), (k, lidx, (text, choices, y, *_))) in enumerate(
        zip(rows, records, strict=True)
    ):
        assert k == name and j == lidx
        if k == "easy":
            labels = r["choices"]["label"]
            assert labels[y] == r["answerKey"] and text == r["question"].strip()
            assert choices == [z.strip() for z in r["choices"]["text"]]
        elif k == "sciq":
            names = ["correct_answer", "distractor1", "distractor2", "distractor3"]
            h = [
                sha256(("three-draws-v1/sciq/%s/%s" % (i, t)).encode()).hexdigest()
                for t in range(4)
            ]
            assert sorted(h)[y] == h[0] and text == r["question"].strip()
            assert choices == [r[n].strip() for _, n in sorted(zip(h, names))]
        elif k == "race":
            assert text == r["article"].strip() + "\n\n" + r["question"].strip()
            assert r["answer"] == chr(65 + y) and choices == [
                z.strip() for z in r["options"]
            ]
        else:
            assert text.startswith(r["ctx"].strip()) and text.endswith(
                "Choose the most plausible continuation."
            )
            assert str(y) == str(r["label"]) and choices == [
                z.strip() for z in r["endings"]
            ]
        v = np.asarray(list(permutations(range(len(choices)))))
        assert len(v) == factorial(len(choices)) and (v == y).sum() == len(v)
        gold.extend(np.argmax(v == y, 1).tolist())
        fixed.extend((v[:, y] == y).tolist())
    return np.array(gold), np.array(fixed)


@contextmanager
def active():
    before = d.provenance

    def anchors(who):
        return dict(
            before(who),
            transfer=sha256_file(__file__),
            date=alt.DATE if who == "ms24" else None,
            tokenizer=sha256_file(alt.__file__),
        )

    # Reuse the exact batch construction, model-scoring, and hit matrix code.
    with ExitStack() as stack:
        stack.enter_context(
            patch.multiple(
                o,
                HASH=PIN,
                PLAN=PLAN,
                BASE=BASE,
                HIDDEN=HIDDEN,
                INVENTORY=BASE / "inventory.json",
                RESULTS=STORED,
                MODELS=o.PRIMARY,
                SETS=SETS,
                SPLITS=tuple(SETS),
                tasks=lambda part: [part],
                read=read,
            )
        )
        stack.enter_context(patch.object(d, "provenance", anchors))
        stack.enter_context(
            patch.multiple(
                panels,
                DEST=BASE / "panels",
                FILES=HIDDEN / "panels",
                grouping=lambda key: [key],
                verify_mapping=verify,
            )
        )
        yield


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument(
        "action", choices=["inventory", "enroll", "run", "grade", "panel", "identity"]
    )
    a.add_argument("who", choices=o.PRIMARY + ("six",))
    a.add_argument("parts", nargs="+", choices=SETS)
    a.add_argument("--check", action="store_true")
    k = a.parse_args()
    with active():
        if k.action == "inventory":
            o.inventory(k.check)
        elif k.action == "panel":
            for name in k.parts:
                panels.collect(name, False, k.check)
        elif k.action == "identity":
            for name in k.parts:
                answer_identity.run(name + "_six", k.check)
        elif k.action == "run":
            order_score.work(k.who, k.parts)
        elif k.action == "grade":
            for name in k.parts:
                order_score.grade(k.who, name)
        else:
            tok = alt.tokenizer(k.who)
            meta = d.provenance(k.who)
            for name in k.parts:
                d.enroll(k.who, name, tok, meta, k.check)
