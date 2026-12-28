"""Recover randomized training contrasts for fixed-seed ranking policies."""

import argparse
import os
from collections import Counter
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file

from . import fallback_fit as f, fallback_stats as st

b = f.b


def check_order(task, seed, n, config, arm, order):
    """Independent reconstruction of treatment signs and matched replay."""
    salt = load_json(b.KEYS)[task][str(seed)]
    top = sorted(range(n), key=lambda i: hx([salt["arm"], i]))[: n // 2]
    x = np.zeros(n, int)
    x[top] = 1
    if arm[-1] in ("x", "y"):
        signs = x if arm.endswith("x") else 1 - x
        target = 3 - 2 * signs
    else:
        target = np.zeros(n, int)
    assert config["losses"] == b.bank.sha_array(target)
    visits = []
    for step in order:
        ids = sum(step, [])
        assert len(ids) == len(set(ids)) == 32 and sum(x[ids]) == 16
        visits.extend(ids)
    assert all(Counter(v) == Counter(range(n)) for v in np.split(np.array(visits), 2))
    return dict(
        groups=len(order), visits=len(visits), active=int(np.count_nonzero(target))
    )


def evaluate(task, reader, n, extra, check=False):
    a, grades, rec = b.load(task, reader, True)
    total = rec["stats"]["train"]
    seeds = b.SEEDS[:n]
    methods = {k: f.METHODS[k] for k in ("main", *extra)}
    assert len(methods) == len(extra) + 1
    draws = [b.design(task, s, total) for s in seeds]
    config, _, _ = f.cfg(task, reader, None, None, rec, a)
    ids = a["read"] + 4 * np.arange(len(a["read"]))[:, None]
    length = (np.diff(a["offset"]) - a["q"])[ids]
    ref, r, sig = f.read_scores(f.folder(task, reader), config, len(a["q"]))
    documents = {"reference": dict(identity=sig, device=r["device"], eval=r["eval"])}
    scores = {}
    jobs = {r["device"]["job"]}
    code = {}
    for tag, arms in methods.items():
        for arm in arms:
            vals = []
            for s in seeds:
                cfg, order, _ = f.cfg(task, reader, arm, s, rec, a, sig)
                x, z, source = f.read_scores(
                    f.folder(task, reader, arm, s), cfg, len(a["q"])
                )
                fit = z["fit"]
                assert (
                    fit["steps"] == len(fit["loss"]) == len(fit["norm"]) == len(order)
                )
                assert fit["initial"]["digest"] != fit["final"]["digest"]
                assert np.isfinite(fit["loss"]).all() and np.isfinite(fit["norm"]).all()
                proof = check_order(task, s, total, cfg, arm, order)
                fixed = dict(
                    initial=fit["initial"],
                    layout=cfg["physical"],
                    draw=cfg["schedule"],
                    eval=z["eval"]["layout"],
                    rate=cfg["rate"],
                    beta=cfg["beta"],
                )
                assert code.setdefault(str(s), fixed) == fixed
                assert z["eval"]["layout"] == r["eval"]["layout"]
                key = f"{arm}_{s}"
                jobs.add(z["device"]["job"])
                documents[key] = dict(
                    identity=source,
                    device=z["device"],
                    eval=z["eval"],
                    extra=proof,
                    final=fit["final"]["digest"],
                    seconds=fit["seconds"],
                    stats=[fit["loss"][0], fit["loss"][-1]],
                )
                vals.append(x[ids])
            scores[arm] = np.stack(vals)
    assert os.environ.get("SLURM_JOB_ID") not in jobs
    result = st.analyze(ref[ids], scores, length, grades, draws, methods)
    for tag, y in result.items():
        if len(methods[tag]) == 1:
            continue
        subs = y["gain"]["all"]
        print(
            task,
            reader,
            n,
            tag,
            [
                (
                    k,
                    round(v["BC"]["mean"], 4),
                    round(v["remove_correct"]["mean"], 4),
                    round(v["all_correct"]["mean"], 4),
                )
                for k, v in subs.items()
            ],
            flush=True,
        )
    rec = dict(
        task=task,
        reader=reader,
        protocol=b.PRE,
        seeds=list(seeds),
        primary=n == 3,
        draws=st.BOOT,
        source=sha256_file(b.lock(task)),
        links=documents,
        checks=code,
        software=[
            sha256_file(x) for x in (__file__, f.__file__, st.__file__, st.sr.__file__)
        ],
        methods=list(methods),
        result=result,
    )
    tag = "_".join(methods)
    path = b.OUT / task / f"{reader}_{tag}_{n}.json"
    if check or path.exists():
        assert load_json(path) == rec
    else:
        print(save_json(path, rec))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=b.TASKS)
    p.add_argument("reader", choices=b.READERS)
    p.add_argument("--n", type=int, choices=(1, 3), default=3)
    p.add_argument("--extra", nargs="*", choices=("stop", "list", "winner"), default=[])
    p.add_argument("--check", action="store_true")
    evaluate(**vars(p.parse_args()))
