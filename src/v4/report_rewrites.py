"""Describe randomized assignment recovery, reversal and post-correction retention."""

import argparse
from itertools import chain
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import rewrites_fit as f, rewrite_stats as st

DRAWS = 10000


def path(reader, task, phase, n):
    return f.OUT / reader / task / f"{phase}_{n}s.json"


def report(reader, task, phase, n, check=False):
    ctx = f.inputs(reader, task)
    x = ctx["data"]
    length = np.diff(x["offset"]) - x["q"]
    assert length.min() >= 1
    pairs, held = ctx["pairs"], ctx["test"]
    assert len(np.intersect1d(pairs, held)) == 0
    old = {"one": (), "last": ("one",), "common": ("one", "last"), "repeat": ("one",)}[
        phase
    ]
    all_names = list(chain.from_iterable(f.STAGES[k] for k in (*old, phase)))
    seeds = {}
    runs = {}
    policies = {stage: [] for stage in (*old, phase)}
    for j in f.SEEDS[task][:n]:
        p = f.plan(ctx, j)
        runs[str(j)] = {}
        seeds[str(j)] = {k: p[k] for k in ("proof", "design")}
        scored = {}
        init = None
        for name in all_names:
            y, info = f.verify(ctx, p, name)
            if len(name) == 1:
                if init is None:
                    init = info["initial"]
                assert info["initial"] == init
            else:
                assert runs[str(j)][name[:-1]]["final"] == info["initial"]
            runs[str(j)][name] = info
            scored[name] = y
        for stage in policies:
            a, b = f.STAGES[stage]
            policies[stage].append((p, scored[a], scored[b]))
    ids = ctx["train_groups"]
    clip = x["clip"][pairs].astype(bool).any(1)
    result, y, sw = st.training(
        ctx["mask"], clip, pairs, length, ids, ctx["ref"], policies[phase], DRAWS
    )
    test = st.heldout(
        held, length, ctx["valid_groups"], ctx["ref"], policies[phase], DRAWS
    )
    delta = {}
    for stage in old:
        u = []
        for p, a, b in policies[stage]:
            u.append(
                st.measures(ctx["mask"], p["signs"], a, b, ctx["ref"], pairs, length)
            )
        v = {key: [z[key] for z in u] for key in y}
        delta[stage] = st.progress(y, v, sw, ids, DRAWS)
    criterion = result["total"]["changed"]["direction"]
    passed = n == 3 and min(criterion["per_seed"]) > 0.5 and criterion["ci95"][0] > 0.5
    out = dict(
        reader=reader,
        task=task,
        phase=phase,
        seeds=n,
        runs=runs,
        schedules=seeds,
        domains=dict(
            randomized=int(ctx["mask"].sum()),
            unchanged=int((~ctx["mask"]).sum()),
            clipped=int(clip[ctx["mask"]].sum()),
            nonrandom_clipped=int(clip[~ctx["mask"]].sum()),
            validation_clipped=int(x["clip"][held].astype(bool).any(1).sum()),
        ),
        protocol=f.TRIAL,
        assignment=sha256_file(f.OUT / "assignments.json"),
        pack=ctx["pack"],
        ref=ctx["manifest"],
        passes=passed,
        current=result,
        heldout=test,
        change=delta,
        programs=[sha256_file(k) for k in (__file__, st.__file__, f.__file__)],
    )
    print(
        reader,
        task,
        phase,
        "primary",
        criterion,
        "held-out",
        test["total"]["mean"],
        flush=True,
    )
    dst = path(reader, task, phase, n)
    if check or dst.exists():
        assert load_json(dst) == out
    else:
        save_json(dst, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=f.d.MODELS)
    p.add_argument("task", choices=f.SEEDS)
    p.add_argument("phase", choices=f.STAGES)
    p.add_argument("--n", type=int, choices=(1, 3), default=3)
    p.add_argument("--check", action="store_true")
    report(**vars(p.parse_args()))
