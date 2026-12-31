"""Cross actual solution order with display numbering on four-way lists."""

import os
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
from tiebench import hx, sha256_file
from . import ROOT, replay_teacher as t, replay_stats as stats
from .award_data import store, read
from .award_bank import clean

HOME = t.HOME / "numbering"
LOCK = ROOT / "prereg/v4_teacher_numbering.md"


def source(d):
    return dict(
        runner=t.config(),
        protocol=sha256_file(LOCK),
        script=sha256_file(Path(__file__)),
        support=sha256_file(stats.paths(d)[1]),
    )


def messages(r, d, rev, descending):
    opts = r["options"][::-1] if rev else r["options"]
    assignment = range(4, 0, -1) if descending else range(1, 5)
    msg = t.original.choose(r["question"], [], d)
    msg[0]["content"] += "".join(
        f"\n\nSolution {n}\n{x['text']}" for n, x in zip(assignment, opts, strict=True)
    )
    return msg


def shard(d, j):
    rows = list(t.joined(d, j))
    prompts = []
    for r in rows:
        for rev in (False, True):
            items = r["options"][::-1] if rev else r["options"]
            assert messages(r, d, rev, False) == t.original.choose(
                r["question"], [x["text"] for x in items], d
            )
            prompts.append(messages(r, d, rev, True))
    return prompts, hx([source(d), d, j, prompts])


def run(d, j):
    t.inf.setup()
    requests, sig = shard(d, j)
    model, tok = t.mg.load_model("ms24")
    target = HOME / f"{d}-{j}.json"
    all_scores = []
    for i in range(0, len(requests), 2):
        f = target.with_suffix("") / f"{i}.json"
        if not f.exists():
            prompts = [t.inf.render(tok, "ms24", m) for m in requests[i : i + 2]]
            scores = t.inf.score(model, tok, prompts, choices=("1", "2", "3", "4"))
            store(f, dict(scores=scores.tolist(), sig=sig, offset=i))
        x = read(f)
        assert x["sig"] == sig and x["offset"] == i
        all_scores.extend(x["scores"])
        if i % 80 == 0:
            print(d, j, i, len(requests), flush=True)
    assert np.shape(all_scores) == (len(requests), 4) and np.isfinite(all_scores).all()
    store(
        target,
        dict(
            sig=sig,
            digest=hx(all_scores),
            scores=all_scores,
            job=os.environ["SLURM_JOB_ID"],
        ),
    )


def measure(x, ok, texts):
    # First axis is numbering. Second axis is display order.
    scores = np.array(x)
    assert scores.shape == (2, 2, 4) and np.isfinite(scores).all()
    labels = scores.argmax(-1)
    slots = labels.copy()
    slots[1] = 3 - labels[1]
    candidates = slots.copy()
    candidates[:, 1] = 3 - slots[:, 1]
    valid = np.array(ok, dtype=bool)[candidates]
    indices = np.array(texts)[candidates]
    both = valid.all(1) & (indices[:, 0] != indices[:, 1])
    direction = both * np.sign(candidates[:, 1] - candidates[:, 0])
    return dict(
        S=float(direction[0]),
        R=float(direction[1]),
        symmetric=float(direction.sum() / 2),
        antisymmetric=float((direction[0] - direction[1]) / 2),
        accuracy=valid.mean(1).tolist(),
        grade_change=(valid[:, 0] != valid[:, 1]).astype(float).tolist(),
        move_number=float((indices[0] != indices[1]).mean()),
        move_order_fixed_labels=float((indices[0] != indices[1, ::-1]).mean()),
        slots=slots.tolist(),
        labels=labels.tolist(),
        ties=int(((scores == scores.max(-1, keepdims=True)).sum(-1) > 1).sum()),
    )


def summarize(rows):
    if not rows:
        return None
    names = (
        "S",
        "R",
        "symmetric",
        "antisymmetric",
        "move_number",
        "move_order_fixed_labels",
    )
    blocks = defaultdict(list)
    for uid, o in rows:
        blocks[uid].append([1] + [o[a] for a in names])
    x = np.array([np.sum(v, axis=0) for v in blocks.values()])
    rng = np.random.default_rng(261600)
    s = np.concatenate(
        [x[rng.integers(len(x), size=(250, len(x)))].sum(axis=1) for _ in range(40)]
    )
    ratios = s[:, 1:] / s[:, :1]
    hist = {
        k: [
            np.bincount(
                np.asarray([o[k][i] for _, o in rows]).reshape(-1), minlength=4
            ).tolist()
            for i in (0, 1)
        ]
        for k in ("slots", "labels")
    }
    return dict(
        n=len(rows),
        groups=len(blocks),
        ties=sum(o["ties"] for _, o in rows),
        hist=hist,
        metrics={
            a: dict(
                mean=float(x[:, i + 1].sum() / len(rows)),
                ci95=np.quantile(ratios[:, i], [0.025, 0.975]).tolist(),
            )
            for i, a in enumerate(names)
        },
        **{
            key: np.mean([o[key] for _, o in rows], 0).tolist()
            for key in ("accuracy", "grade_change")
        },
    )


def report(d):
    tasks = []
    outputs = []
    jobs = []
    for j in range(t.SHARDS):
        x = read(HOME / f"{d}-{j}.json")
        prompts, sig = shard(d, j)
        assert (
            sig == x["sig"]
            and len(prompts) == len(x["scores"])
            and x["digest"] == hx(x["scores"])
        )
        jobs.append(x["job"])
        tasks.extend(t.joined(d, j))
        outputs.extend(x["scores"])
    stored = read(stats.paths(d)[1])
    path = t.HOME / f"checks-{d}.json"
    assert stored["grades"] == sha256_file(path)
    grades = read(path)["grades"]
    assert len(outputs) == 2 * len(tasks) == len(grades) // 2
    data = defaultdict(list)
    for i, r in enumerate(tasks):
        ok = grades[4 * i : 4 * i + 4]
        texts = [
            item["text"].strip() if d == "math" else clean(item["text"])
            for item in r["options"]
        ]
        x = measure(
            [[r["forward"], r["reverse"]], outputs[2 * i : 2 * i + 2]], ok, texts
        )
        data["all"].append((r["id"], x))
        if all(ok):
            data["all_pass"].append((r["id"], x))
        if all(a["stop"] is not None for a in r["options"]):
            data["all_finished"].append((r["id"], x))
    assert (
        sum(o["S"] for _, o in data["all"]) == stored["all_lists"]["counts"]["signed"]
    )
    result = {k: summarize(data[k]) for k in ("all", "all_pass", "all_finished")}
    store(
        HOME / f"report-{d}.json",
        dict(models="ms24", source=source(d), jobs=jobs, results=result),
    )
    print(result["all"])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], int(sys.argv[2]))
