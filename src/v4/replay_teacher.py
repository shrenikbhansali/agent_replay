"""Blind two-view collection with a single immutable proposal bank per task."""

import os
from pathlib import Path
import random
import sys
import time
import numpy as np
from tiebench import hx, sha256_file
from . import ROOT, math_generate as mg, recognition_infer as inf
from . import award_collect as original, award_transfer as mixed
from .award_data import OUT, read, store

HOME = OUT / "teacher"
LOCK = ROOT / "prereg/v4_teacher_replay.md"
PROPOSERS = ("q314", "o332")
SHARDS = 4


def config():
    return dict(
        script=sha256_file(Path(__file__)),
        plan=sha256_file(LOCK),
        inputs=mixed.context(),
        models={k: sha256_file(ROOT / f"env/{k}.json") for k in PROPOSERS},
    )


def path(key, j):
    assert key in (*PROPOSERS, "math", "code") and j in range(SHARDS)
    return HOME / f"{key}-{j}.json"


def todo(key, j):
    assert key in PROPOSERS
    group = [r for r in mixed.taco() if r["part"] == "train"]
    assert len(group) == len({x["id"] for x in group}) == 384
    return [
        dict(
            id=r["id"],
            q=r["question"],
            draw=i,
            seed=inf.seed("code", "teacher-replay", 0, r["id"], "draw", key, i),
        )
        for r in group[j::SHARDS]
        for i in range(2)
    ]


def verify(key, j, requests):
    data = read(path(key, j))
    assert data["sig"] == hx([config(), key, j, requests])
    assert data["digest"] == hx(data["answers"])
    assert len(data["answers"]) == len(requests)
    return data["answers"]


def lists(domain, j):
    if domain == "math":
        rows = original.judge_tasks("math", j)
        scored = original.checked("judge-math", j, rows)
        for r, x in zip(rows, scored, strict=True):
            assert r["part"] == "train" and (r["id"], r["bank"]) == (x["id"], x["bank"])
            assert int(np.argmax(x["scores"])) == x["pick"]
            yield dict(r, forward=x["scores"])
        return
    assert domain == "code"
    pools = [verify(key, j, todo(key, j)) for key in PROPOSERS]
    for i, r in enumerate([x for x in mixed.taco() if x["part"] == "train"][j::SHARDS]):
        options = [v for pool in pools for v in pool[2 * i : 2 * i + 2]]
        assert len(options) == 4 and all(v["id"] == r["id"] for v in options)
        assert [(x["model"], x["draw"]) for x in options] == [
            (k, a) for k in PROPOSERS for a in (0, 1)
        ]
        random.Random(hx(["replay-order", r["id"]])).shuffle(options)
        yield dict(r, options=options, bank=0)


def judge_requests(rows):
    return [
        dict(
            id=r["id"],
            bank=r["bank"],
            reverse=rev,
            messages=original.choose(
                r["question"],
                [a["text"] for a in (r["options"][::-1] if rev else r["options"])],
                "math" if "forward" in r else "code",
            ),
        )
        for r in rows
        for rev in ((True,) if "forward" in r else (False, True))
    ]


def joined(domain, j):
    rows = list(lists(domain, j))
    selected = iter(verify(domain, j, judge_requests(rows)))
    for r in rows:

        def take(rev):
            a = next(selected)
            assert (a["id"], a["bank"], a["reverse"]) == (r["id"], r["bank"], rev)
            return a["scores"]

        forward = r["forward"] if "forward" in r else take(False)
        reverse = take(True)
        assert np.asarray([forward, reverse]).shape == (2, 4)
        assert np.isfinite([forward, reverse]).all()
        yield dict(r, forward=forward, reverse=reverse)
    assert next(selected, None) is None


def worker(key, j):
    os.umask(0o077)
    inf.setup()
    propose = key in PROPOSERS
    modelkey = key if propose else "ms24"
    requests = todo(key, j) if propose else judge_requests(list(lists(key, j)))
    if propose:
        assert len(set(r["seed"] for r in requests)) == len(requests)
    output = path(key, j)
    if output.exists():
        verify(key, j, requests)
        return
    started = time.monotonic()
    sig = hx([config(), key, j, requests])
    model, tok = mg.load_model(modelkey)
    batch = {"q314": 16, "o332": 8, "ms24": 2}[modelkey]
    answers = []
    for n in range(0, len(requests), batch):
        rows = requests[n : n + batch]
        p = output.with_suffix("") / f"{n}.json"
        if not p.is_file():
            prompts = [
                inf.render(
                    tok,
                    modelkey,
                    original.solve("code", dict(question=r["q"]))
                    if propose
                    else r["messages"],
                )
                for r in rows
            ]
            if propose:
                generated = inf.propose(
                    model, tok, prompts, [r["seed"] for r in rows], 512
                )
                data = [
                    dict(
                        id=r["id"], draw=r["draw"], model=modelkey, seed=r["seed"], **v
                    )
                    for r, v in zip(rows, generated, strict=True)
                ]
            else:
                scores = inf.score(model, tok, prompts, choices=("1", "2", "3", "4"))
                data = [
                    dict(
                        id=r["id"],
                        bank=r["bank"],
                        reverse=r["reverse"],
                        scores=a.tolist(),
                    )
                    for r, a in zip(rows, scores, strict=True)
                ]
            store(p, dict(sig=sig, n=n, rows=data, job=os.environ["SLURM_JOB_ID"]))
        part = read(p)
        assert part["sig"] == sig and part["n"] == n and len(part["rows"]) == len(rows)
        answers.extend(part["rows"])
        if n % (batch * (4 if propose else 40)) == 0:
            print(
                key,
                j,
                len(answers),
                len(requests),
                round(time.monotonic() - started, 1),
                flush=True,
            )
    store(
        output,
        dict(
            sig=sig, digest=hx(answers), answers=answers, job=os.environ["SLURM_JOB_ID"]
        ),
    )
    verify(key, j, requests)


if __name__ == "__main__":
    worker(sys.argv[1], int(sys.argv[2]))
