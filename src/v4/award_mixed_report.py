"""Paired development estimates across banks and problem stems with simultaneous screens."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import os
import sys
import numpy as np
from tiebench import sha256_file, hx
from . import award_matrix as m
from .award_data import store, read, load
from .award_bank import grade as verify, clean
from .math_data import numeric, boxed
from .recognition_code import grade as execute


def path(k, b, arm):
    return m.root(k, b, arm) / "grades.json"


def grade(k, b, arm):
    assert os.environ["SLURM_JOB_PARTITION"] == "ice-cpu"
    cfg = dict(
        key=k,
        arm=arm,
        seed=260100 + b,
        code=m.tr.identity(),
        data=m.source(),
        cap=512,
        base=arm in m.UNTRAINED,
    )
    obj, raw = m.tr.verify(m.root(k, b, arm), cfg)
    keys = {**load("math", True), **m.acq.taco(True)}
    tasks = list(m.evaluation())
    assert len(tasks) == len(raw)

    def check(pair):
        ((r, order, cs), x) = pair
        if not x["ended"]:
            return False
        if r["domain"] == "math":
            return verify(("math", dict(text=x["raw"], stop=1), keys[r["id"]]))
        inputs, outputs = zip(*keys[r["id"]])
        return execute(clean(x["raw"]), "stdin", list(inputs), list(outputs))["passed"]

    with ThreadPoolExecutor(4) as pool:
        grades = list(pool.map(check, zip(tasks, raw, strict=True)))
    info = dict(
        job=obj["job"],
        seconds=obj["seconds"],
        prompts=obj["prompts"],
        answers=obj["answers"],
        capped=sum(not x["ended"] for x in raw),
        tokens=sum(x["n_out"] for x in raw),
    )
    if obj["stats"]:
        st = obj["stats"]
        info.update(
            targets=st["targets"],
            initial=st["initial"],
            order=st["order"],
            steps=st["steps"],
            training_tokens=st["tokens"],
            train_seconds=st["seconds"],
            final=st["final"],
        )
    store(
        path(k, b, arm),
        dict(
            config=cfg, source=sha256_file(Path(__file__)), receipt=info, grades=grades
        ),
    )
    print(k, b, arm, len(raw), sum(grades))


def collect(k, arms, indices):
    scores = {}
    receipts = {}
    shared = {}
    for arm in arms:
        x = []
        for b in [0] if arm in m.UNTRAINED else m.BLOCKS:
            rec = read(path(k, b, arm))
            info = rec["receipt"]
            assert rec["source"] == sha256_file(Path(__file__))
            assert rec["config"] == dict(
                key=k,
                arm=arm,
                seed=260100 + b,
                code=m.tr.identity(),
                data=m.source(),
                cap=512,
                base=arm in m.UNTRAINED,
            )
            if arm in m.MAIN + m.AUX:
                marker = hx(
                    [
                        info[v]
                        for v in (
                            "prompts",
                            "targets",
                            "initial",
                            "order",
                            "steps",
                            "training_tokens",
                        )
                    ]
                )
                assert shared.setdefault(b, marker) == marker
            receipts[f"{arm}-{b}"] = info
            x.append(rec["grades"])
        arr = np.array(x, float)
        if len(x) == 1:
            arr = np.repeat(arr, len(m.BLOCKS), 0)
        scores[arm] = {t: arr[:, idx] for t, idx in indices.items()}
    return scores, receipts


def interval(data, alpha):
    # Paired draws across arms, independent problems by domain, same collection blocks in both.
    vals = np.stack([a.mean(1) for a in data.values()])
    rng = np.random.default_rng(260200)
    z = np.zeros((10000, len(m.BLOCKS)))
    for a in data.values():
        n = a.shape[1]
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
        z += w @ a.T / len(data)
    b = rng.multinomial(
        len(m.BLOCKS), np.full(len(m.BLOCKS), 1 / len(m.BLOCKS)), size=len(z)
    ) / len(m.BLOCKS)
    d = (z * b).sum(1) * 100
    return dict(
        pp=float(vals.mean() * 100),
        blocks=(vals.mean(0) * 100).tolist(),
        domains={k: float(a.mean() * 100) for k, a in data.items()},
        ci95=np.quantile(d, [0.025, 0.975]).tolist(),
        lb=float(np.quantile(d, alpha)),
    )


def score(k, phase):
    items = list(m.evaluation())
    indices = {
        (d, t): [i for i, (r, v, _) in enumerate(items) if r["domain"] == d and v == t]
        for d in m.DOMAINS
        for t in ("first", "last", "shift", "original")
    }
    assert all(indices.values())
    for d in m.DOMAINS:
        assert [items[i][0]["id"] for i in indices[d, "first"]] == [
            items[i][0]["id"] for i in indices[d, "last"]
        ]
    arms = (
        m.MAIN
        if phase == "mechanism"
        else (m.MAIN + m.AUX if phase == "timing" else m.MAIN + m.SIMPLE + m.UNTRAINED)
    )
    x, logs = collect(k, arms, indices)
    absolute = {
        name: {
            d: {
                v: float(100 * a[d, v].mean())
                for v in ("first", "last", "original", "shift")
            }
            for d in m.DOMAINS
        }
        for name, a in x.items()
    }

    def diff(left, right, kind="gap", alpha=0.005):
        def stat(a, d):
            return (
                x[a][d, "first"] - x[a][d, "last"] if kind == "gap" else x[a][d, kind]
            )

        return interval({d: stat(left, d) - stat(right, d) for d in m.DOMAINS}, alpha)

    comparisons = {}
    if phase == "mechanism":
        for lhs, rhs in [
            ("logged", "whole"),
            ("logged", "local"),
            ("outside", "whole"),
            ("outside", "local"),
            ("placebo", "local"),
        ]:
            comparisons[lhs + "-" + rhs] = diff(lhs, rhs)
        primary = comparisons["outside-local"]
        success = (
            all(v["lb"] > 0 for v in comparisons.values())
            and primary["pp"] >= 5
            and min(primary["blocks"]) > 0
        )
    elif phase == "timing":
        comparisons = {arm: diff("logged", arm) for arm in m.AUX}
        success = False
    else:
        references = ("logged", "whole", *m.SIMPLE, *m.UNTRAINED)
        alpha = 0.05 / (4 * len(references))
        for arm in references:
            shifted = diff("local", arm, "shift", alpha)
            orig = diff("local", arm, "original", alpha)
            comparisons[arm] = dict(
                shifted=shifted,
                original=orig,
                pass_screen=shifted["pp"] >= 2
                and shifted["lb"] > 0
                and min(shifted["domains"].values()) > 0
                and orig["lb"] > -1,
            )
        success = all(v["pass_screen"] for v in comparisons.values())
    return dict(
        advance=success, comparisons=comparisons, absolute=absolute, receipts=logs
    )


def baselines():
    results = {}
    for d in m.DOMAINS:
        for label in ("original", "shift"):
            rows = [r for r, v, _ in m.evaluation() if v == label and r["domain"] == d]
            base = {
                "count": len(rows),
                "first": 100 * sum(0 in r["pass_idxs"] for r in rows) / len(rows),
                "available": 100 * sum(bool(r["pass_idxs"]) for r in rows) / len(rows),
            }
            if d == "math":

                def choice(r):
                    vals = [numeric(boxed(t)) for t in r["candidates"]]
                    freq = Counter(t for t in vals if t is not None)
                    return max(range(4), key=lambda i: freq[vals[i]])

                base["plurality"] = (
                    100 * sum(choice(r) in r["pass_idxs"] for r in rows) / len(rows)
                )
            results[d + "-" + label] = base
    return results


def report(phase):
    assert phase in ("mechanism", "timing", "utility")
    results = {k: score(k, phase) for k in m.KEYS}
    success = all(r["advance"] for r in results.values())
    out = dict(
        models=results,
        release=success if phase == "mechanism" else False,
        screen_pass=success,
        baselines=baselines(),
        plan=sha256_file(m.LOCK),
        source=sha256_file(Path(__file__)),
    )
    store(m.HOME / f"{phase}.json", out)
    print(phase, success)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 1:
        report(a[0])
    else:
        grade(a[0], int(a[1]), a[2])
