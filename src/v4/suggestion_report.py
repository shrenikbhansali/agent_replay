"""Rebuild training and grading inputs independently of GPU execution, then aggregate."""

import argparse
import os
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import suggestion_run as run, suggestion_data as d, suggestion_stats as stats


def collect(reader, source, arm, seed, inputs):
    tr, ev, ref, conflicts, sample = inputs
    target, cfg = run.station(reader, source, arm, seed, ref)
    job = load_json(target / "complete.json")
    assert job["config"] == cfg and job["job"] != os.environ["SLURM_JOB_ID"]
    assert len(ev) == job["n"] == ref["n"]
    initial = None
    if cfg["proof"]:
        proof = run.assignment(tr, source, arm, seed)[1]
        work = job["train"]
        assert proof == work["contract"] == cfg["proof"]
        assert work["initial"] != work["final"]
        assert (
            len(work["losses"]) == proof["steps"] and np.isfinite(work["losses"]).all()
        )
        initial = work["initial"]
    else:
        assert job["train"] is None
    path = target / (job["job"] + ".gz")
    assert sha256_file(path) == job["outputs"]
    outputs = {}
    for row, (uid, tokens) in zip(d.td.cache.decode(path), ev, strict=True):
        assert row["id"] == uid and row["n_in"] == len(tokens)
        assert isinstance(row["raw"], str) and isinstance(row["ended"], bool)
        assert 1 <= row["n_out"] <= cfg["cap"]
        assert row["ended"] or row["n_out"] == cfg["cap"]
        outputs[uid] = row
    assert len(outputs) == len(ev)
    grades = stats.grade(outputs, conflicts, sample)
    receipt = dict(
        job=job["job"],
        seconds=job["seconds"],
        gpu=job["gpu"],
        initial=initial,
        source=hx(job),
        counts=cfg["proof"]["counts"] if cfg["proof"] else None,
    )
    return grades, receipt


def context(reader):
    tr, ev, ref = d.load(reader)
    conflicts, sample, _ = d.cases()
    assert hx([k for k, text in d.evaluation(conflicts, sample)]) == ref["population"]
    return tr, ev, ref, conflicts, sample


def check(reader):
    d.prepare(reader, verify=True)
    inputs = context(reader)
    # Structural checks alone release further seeds. No performance threshold.
    jobs = {}
    for source, arm, seed in (("base", "base", 0), ("tie", "follow", d.SEEDS[0])):
        grades, stamp = collect(reader, source, arm, seed, inputs)
        assert all(
            np.isfinite(list(v.values())).all()
            for v in stats.summary([grades])["macro"].values()
        )
        jobs[arm] = stamp
    save_json(
        d.HOME / f"checked-{reader}.json",
        dict(
            plan=d.gate.PLAN,
            reader=reader,
            source=sha256_file(__file__),
            jobs=jobs,
            job=os.environ["SLURM_JOB_ID"],
        ),
    )
    print("checked", reader, flush=True)


def report(reader, source):
    proof = load_json(d.HOME / f"checked-{reader}.json")
    inputs = context(reader)
    base, stamp = collect(reader, "base", "base", 0, inputs)
    assert stamp == proof["jobs"]["base"]
    estimates = {"base": stats.summary([base])}
    receipts = {"base": [stamp]}
    data = {}
    arms = d.TIES if source == "tie" else d.LOGGED
    for arm in arms:
        data[arm], receipts[arm] = [], []
        for seed in d.SEEDS:
            grades, stamp = collect(reader, source, arm, seed, inputs)
            data[arm].append(grades)
            receipts[arm].append(stamp)
        estimates[arm] = stats.summary(data[arm])
        print("graded", reader, source, arm, flush=True)
    for j in range(len(d.SEEDS)):
        assert len({receipts[a][j]["initial"] for a in arms}) == 1
    comparisons = dict(main=stats.contrast(data, {arms[0]: 1, arms[1]: -1}))
    if source == "tie":
        assert receipts["follow"][0] == proof["jobs"]["follow"]
        comparisons["residual"] = stats.contrast(
            data, dict(sharedfollow=1, sharedoppose=-1)
        )
        comparisons["attenuation"] = stats.contrast(
            data, dict(follow=1, oppose=-1, sharedfollow=-1, sharedoppose=1)
        )
    else:
        comparisons["removal"] = stats.contrast(data, dict(keep=1, remove=-1))
    result = dict(
        plan=d.gate.PLAN,
        reader=reader,
        source=source,
        phases=list(d.SEEDS),
        tasks=list(d.TASKS),
        n={t: len(inputs[3][t]) for t in d.TASKS},
        utility_n={t: len(inputs[4][t]) for t in d.TASKS},
        jobs=receipts,
        pack=hx(inputs[2]),
        grader=sha256_file(stats.__file__),
        analysis=sha256_file(__file__),
        job=os.environ["SLURM_JOB_ID"],
        absolute_rates_pct=estimates,
        contrasts=comparisons,
    )
    save_json(d.HOME / f"report-{reader}-{source}.json", result)
    print(reader, source, comparisons["main"])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("reader", choices=d.READERS)
    cli.add_argument("mode", choices=("check", *d.SOURCES))
    args = cli.parse_args()
    if args.mode == "check":
        check(args.reader)
    else:
        report(args.reader, args.mode)
