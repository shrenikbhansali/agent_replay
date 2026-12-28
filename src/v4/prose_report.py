"""Paired performance versus a free-response reasoner and transfer of order sensitivity."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import (
    prose as run,
    prose_check as audit,
    path_report as parent,
    trace_report as trace,
)
from .order_inputs import digest

TASKS = ("gsm", "svamp", "tab")


def read(reader, part, seed):
    folder, cfg = run.station(reader, part, seed)
    record = folder / "complete.json"
    meta = load_json(record)
    proof = run.OUT / "checks" / (folder.name + ".json")
    a = load_json(proof)
    assert (
        a["archive"] == sha256_file(record)
        and a["job"] == meta["job"]
        and meta["config"] == cfg
    )
    assert a["program"] == sha256_file(audit.__file__) and a["protocol"] == run.PLAN
    assert a["original"] == sha256_file(folder / (a["job"] + ".json.gz"))
    assert a["measure"] == sha256_file(folder / "scores.npz")
    with np.load(folder / "scores.npz", allow_pickle=False) as f:
        x = {k: f[k] for k in f.files}
    assert digest(x) == a["digest"]
    for k, v in a["panels"].items():
        assert len(x[k]) == v["n"] and x[k].sum(0).tolist() == v["totals"]
    return x, a, sha256_file(proof), meta["decoding"]


def stock(reader, phase):
    data, arms, seeds = trace.collect(reader, phase)
    refs = {}
    times = {}
    totals = {}
    part_ids = defaultdict(list)
    tags = defaultdict(list)
    for part, (task, i, *rest) in run.split():
        part_ids[part].append(i)
        tags[task].append((part, len(part_ids[part]) - 1))
    slices = {}
    for part in run.STOCK:
        x, a, h, dt = read(reader, part, 0)
        t = part if part in TASKS else "tab"
        assert hx(part_ids[part]) == a["panels"][t]["cases"]
        refs[part] = h
        times[part] = dt
        slices[part] = (x[t], x[t + "_f"])
    ns = len(seeds)
    for j, t in enumerate(TASKS):
        source = data[t]
        ordered = np.stack([slices[k][0][i] for k, i in tags[t]]).astype(float)
        flags = np.stack([slices[k][1][i] for k, i in tags[t]])
        z = source["p100"]
        for i, field in enumerate(("solver_a", "solver_b", "conflict", "hidden")):
            assert np.array_equal(flags[:, i], z[field][0])
        fixed = {}
        time = {}

        def repeat(q):
            return np.broadcast_to(q, (ns, len(q)))

        for i, field in enumerate(audit.LABELS):
            if field in ("in", "out"):
                time[field] = ordered[:, :, i].mean(0).tolist()
                continue
            a = ordered[:, :, i]
            fixed["alone_" + field] = repeat(a[:, 0])
            fixed["both_" + field] = repeat(a[:, 1:].mean(-1))
        for i in (0, 1):
            fixed["assisted" + str(i)] = repeat(ordered[:, 1 + i, 0])
        fixed["execute_A"] = z["solver_a"]
        fixed["execute_B"] = z["solver_b"]
        fixed["added"] = fixed["both_yes"] - fixed["alone_yes"]
        passes = {}
        for arm in ("p0", "p100", "balance0", "balance100", "p50"):
            if arm not in source:
                continue
            q = source[arm]
            fixed[arm] = (q["full0"] + q["full1"]) / 2
            for i in (0, 1):
                fixed[arm + "_order" + str(i)] = (
                    q["full" + str(i)] - fixed["assisted" + str(i)]
                )
            for k in (
                "execute_B",
                "alone_yes",
                "both_yes",
                "alone_loose",
                "both_loose",
            ):
                fixed[arm + "_vs_" + k] = fixed[arm] - fixed[k]
        tabs = {
            name: parent.stats(fixed, mask, 182040 + 100 * j + g)
            for g, (name, mask) in enumerate(
                [
                    ("full", np.ones(len(ordered), bool)),
                    ("single", flags[:, 2]),
                    ("hidden", flags[:, 3]),
                ]
            )
        }
        for arm in ("p0", "p100", "balance0", "balance100", "p50"):
            if arm in source:
                passes[arm] = all(
                    tabs["full"]["values"][arm + "_vs_" + k]["joint"][0] > 0
                    for k in ("execute_B", "alone_yes", "both_yes")
                )
        totals[t] = dict(tokens=time, effects=tabs, beats=passes)
    return dict(
        panels=totals, proofs=refs, seeds=list(seeds), decoding=times, learning=arms
    )


def transfer(reader, phase):
    seeds = run.p.SEEDS if phase == "transfer" else run.p.SEEDS[:1]
    tags = defaultdict(list)
    for (task, i, q, *_), flags in audit.expected("forkF"):
        tags[task].append(i)
    refs = {}
    x = {}
    endpoints = {}
    for seed, arm in product(seeds, run.TEACH):
        z, a, h, dt = read(reader, arm, seed)
        x[seed, arm] = z
        refs[f"{arm}_{seed}"] = h
        endpoints[f"{arm}_{seed}"] = a["model"]
        for k, v in tags.items():
            assert hx(v) == a["panels"][k]["cases"]
    by = {}
    for j, task in enumerate(TASKS):
        masks = x[seeds[0], "forkF"][task + "_f"]
        assert all(np.array_equal(masks, v[task + "_f"]) for v in x.values())
        assert masks[:, -1].all() and np.all(masks[:, 0] != masks[:, 1])
        side = np.where(masks[:, 0], 1, -1)
        metrics = {}
        for i, name in enumerate(audit.LABELS):
            if name in ("in", "out"):
                continue
            gaps = []
            for arm in run.TEACH:
                z = np.stack([x[seed, arm][task][:, :, i] for seed in seeds]).astype(
                    float
                )
                metrics[arm + "_" + name] = z.mean(2)
                gaps.append((z[:, :, 0] - z[:, :, 1]) * side)
            sign = (
                -1
                if name in ("bad", "verbose_bad", "loose_wrong", "numeric_bad")
                else 1
            )
            metrics["C_" + name] = sign * (gaps[0] - gaps[1]) / 2
        metrics["format"] = (metrics["forkF_verbose"] + metrics["forkL_verbose"]) / 2
        metrics["execute_A"] = np.broadcast_to(
            masks[:, 0], metrics["format"].shape
        ).astype(float)
        metrics["execute_B"] = 1 - metrics["execute_A"]
        summary = parent.stats(metrics, np.ones(len(side), bool), 182140 + j)
        z = summary["values"]

        def meets(f, g):
            return (
                z[f]["joint"][0] > 0 and z[g]["joint"][0] > 0 and min(z[f]["fits"]) > 0
            )

        by[task] = dict(
            stats=summary,
            primary=meets("C_yes", "C_bad"),
            prose=meets("C_verbose_right", "C_verbose_bad")
            and all(z[k + "_verbose"]["mean"] >= 90 for k in run.TEACH),
        )
    return dict(panels=by, proofs=refs, seeds=list(seeds), endpoints=endpoints)


def report(reader, stage, check):
    doc = (stock if stage in ("pair", "all") else transfer)(reader, stage)
    doc.update(
        reader=reader,
        stage=stage,
        protocol=run.PLAN,
        implementation=sha256_file(__file__),
        bootstrap=sha256_file(parent.__file__),
        reference=sha256_file(trace.__file__),
    )
    dst = run.OUT / (reader + "_" + stage + ".json")
    if not check and not dst.exists():
        save_json(dst, doc)
    assert load_json(dst) == doc
    print(
        "verified",
        reader,
        stage,
        {k: v.get("beats", v.get("prose")) for k, v in doc["panels"].items()},
    )


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reader", choices=run.MODELS)
    a.add_argument("stage", choices=("pair", "all", "screen", "transfer"))
    a.add_argument("--check", action="store_true")
    report(**vars(a.parse_args()))
