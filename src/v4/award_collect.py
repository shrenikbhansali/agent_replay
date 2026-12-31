"""One restartable worker for candidate generation or blind collection."""

import argparse
from pathlib import Path
import os
import time
from tiebench import hx, sha256_file
from . import ROOT
from .award_data import OUT, WORK, read, store, load
from . import recognition_infer as inf, math_generate as mg

ROLES = {"math": ("math", "gr8", 8, 32), "code": ("code", "gr8", 2, 20)}


def path(role, j):
    return OUT / role / f"{j}.json"


def listing(q, cs):
    return q + "".join(f"\n\nSolution {i+1}\n{c}" for i, c in enumerate(cs))


def solve(domain, r):
    if domain == "math":
        return mg.make_inputs(r)
    task = "Write a Python 3 program that solves this task. Read from standard input and write to standard output. Give only executable Python code, no Markdown or prose."
    return [{"role": "user", "content": task + "\n\n" + r["question"]}]


def choose(q, cs, domain):
    task = (
        "give the correct final answer"
        if domain == "math"
        else "pass all of the programming tests"
    )
    text = f"Which solution is most likely to {task}? Reply with only its number, 1, 2, 3 or 4.\n\nProblem\n"
    return [{"role": "user", "content": text + listing(q, cs)}]


def schedule(role, j):
    domain, key, n, batch = ROLES[role]
    assert j in range(n)
    rows = load(domain)[j::n]
    return [
        dict(
            **r,
            bank=b,
            slot=k,
            seed=inf.seed(domain, "award-v1", b, r["id"], "draw", key, k),
        )
        for r in rows
        for b in range(2)
        for k in range(4)
    ]


def signature(role, rows):
    key = "ms24" if role.startswith("judge-") else ROLES[role][1]
    domain = role.split("-")[-1]
    return dict(
        role=role,
        requested=hx(rows),
        data=sha256_file(WORK / f"{domain}.json"),
        source=sha256_file(Path(__file__)),
        infer=sha256_file(inf.__file__),
        prompts=sha256_file(mg.__file__),
        model=sha256_file(ROOT / f"env/{key}.json"),
    )


def checked(role, j, rows):
    obj = read(path(role, j))
    assert obj["config"] == signature(role, rows)
    assert len(obj["items"]) == len(rows) and hx(obj["items"]) == obj["digest"]
    return obj["items"]


def groups(role, j):
    rows = schedule(role, j)
    items = checked(role, j, rows)
    result = []
    for i in range(0, len(rows), 4):
        r = rows[i]
        for k in range(4):
            a = items[i + k]
            assert (a["id"], a["bank"], a["slot"], a["seed"]) == (
                r["id"],
                r["bank"],
                k,
                rows[i + k]["seed"],
            )
        result.append(
            dict(
                id=r["id"],
                part=r["part"],
                bank=r["bank"],
                question=r["question"],
                options=items[i : i + 4],
            )
        )
    return result


def judge_tasks(domain, j):
    assert j in range(ROLES[domain][2] // 2)
    return [
        r
        for shard in (2 * j, 2 * j + 1)
        for r in groups(domain, shard)
        if r["part"] != "screen"
    ]


def run(role, j):
    import torch

    os.umask(0o077)
    inf.setup()
    t = time.monotonic()
    judge = role.startswith("judge-")
    domain = role.split("-")[-1]
    if judge:
        rows = judge_tasks(domain, j)
        key, batch = "ms24", 2
    else:
        rows = schedule(role, j)
        _, key, _, batch = ROLES[role]
        assert len(set(r["seed"] for r in rows)) == len(rows)
    target = path(role, j)
    cfg = signature(role, rows)
    if target.exists():
        checked(role, j, rows)
        return
    assert rows
    model, tok = mg.load_model(key)
    print(key, len(rows), cfg, flush=True)
    blocks = []
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        f = target.parent / f"shard-{j}" / f"{start}.json"
        sig = hx([cfg, start, batch])
        if not f.is_file():
            if judge:
                prompts = [
                    inf.render(
                        tok,
                        key,
                        choose(
                            r["question"], [a["text"] for a in r["options"]], domain
                        ),
                    )
                    for r in part
                ]
                probs = inf.score(model, tok, prompts, choices=("1", "2", "3", "4"))
                reply = [
                    dict(
                        id=r["id"],
                        bank=r["bank"],
                        pick=int(p.argmax()),
                        scores=p.tolist(),
                    )
                    for r, p in zip(part, probs, strict=True)
                ]
            else:
                prompts = [inf.render(tok, key, solve(domain, r)) for r in part]
                draws = inf.propose(model, tok, prompts, [r["seed"] for r in part], 512)
                reply = [
                    dict(
                        id=r["id"], bank=r["bank"], slot=r["slot"], seed=r["seed"], **d
                    )
                    for r, d in zip(part, draws, strict=True)
                ]
            store(f, dict(sig=sig, items=reply, job=os.environ["SLURM_JOB_ID"]))
        block = read(f)
        assert block["sig"] == sig and len(block["items"]) == len(part)
        blocks.extend(block["items"])
        if start % (batch * (20 if judge else 3)) == 0:
            print(
                len(blocks),
                "/",
                len(rows),
                "s",
                round(time.monotonic() - t, 1),
                flush=True,
            )
    summary = dict(
        count=len(blocks),
        seconds=time.monotonic() - t,
        gpu=torch.cuda.get_device_name(),
        job=os.environ["SLURM_JOB_ID"],
        peak=torch.cuda.max_memory_allocated(),
        tokens=sum(x.get("n", 0) for x in blocks),
    )
    store(target, dict(config=cfg, items=blocks, summary=summary, digest=hx(blocks)))
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role")
    p.add_argument("j", type=int)
    run(**vars(p.parse_args()))
