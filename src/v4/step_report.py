"""Independent checks of exposure, optimizer diagnostics, endpoints and held-out results."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    step_control as c,
    step_eval as read,
    report_names,
    cross_metrics,
    path_check,
)


def verify_run(rec):
    cfg = rec["config"]
    mode, reader, kind, seed = (cfg[k] for k in ("mode", "reader", "kind", "seed"))
    tok = c.p.tokenizers([reader])[reader] if mode != "math" else None
    batch, actions, proof = c.data(cfg, tok)
    assert proof == rec["contract"]
    series = rec["series"]
    n = proof["steps"]
    assert n == len(series)
    matches = []
    units = []
    active = []
    dropped = []
    errors = []
    steps = []
    lr = []
    for i, row in enumerate(series):
        r = proof["n"] // 4
        positions = actions[i * r : (i + 1) * r]
        assert row["active"] == sum(j is not None for j in positions)
        assert i + 1 == row["point"] and c.stepsize(i, n) == row["lr"]
        values = row["states"]
        assert len(values) == len(row["losses"]) == len(c.ARMS)
        limit = min(q["unit" if kind == "raw" else "full"] for q in values)
        assert limit == row["target"]
        active.append(bool(row["active"]))
        assert limit == 0 if not active[-1] else limit >= 0
        target = 0.0 if row["dropped"] else limit
        dropped.append(row["dropped"])
        assert not row["dropped"] or limit > 0
        lr.append(row["lr"])
        signed = []
        for q in values:
            a = q["scale"]
            assert 0 <= a <= 1 and all(np.isfinite(y) for y in q.values())
            assert abs(q["unit"] * a - q["raw"]) < 0.0001 * q["raw"] + 1e-12
            signed.append(q["raw" if kind == "raw" else "actual"])
        if target:
            assert max(signed) < min(signed) * 1.002
            errors.append(max(abs(z / target - 1) for z in signed))
            assert errors[-1] < 0.002
        else:
            assert max(signed) == 0
        units.append(limit)
        matches.append(target)
        steps.append(values)
    blocks = np.array_split(np.array(matches), 4)
    quarters = [int((z > 0).sum()) for z in blocks]
    assert (
        sum(active) > 0 and np.isfinite(np.array([r["losses"] for r in series])).all()
    )
    summary = {}
    signed = {}
    for i, a in enumerate(c.ARMS):
        path = rec["paths"][a]
        assert path["final"] != cfg["initial"]
        loss = np.asarray(path["endpoints"])
        assert loss.shape == (proof["treated"], 2) and np.isfinite(loss).all()
        signed[a] = loss.mean(0)
        arows = defaultdict(list)
        for t in steps:
            for k, v in t[i].items():
                arows[k].append(v)
        vals = {key: np.array(seq) for key, seq in arows.items()}
        stats = {}
        for name, series1 in vals.items():
            cutoff = series1[active]
            stats[name] = dict(
                total=float(series1.sum()),
                median=float(np.median(cutoff)),
                quartiles=[float(v.sum()) for v in np.array_split(series1, 4)],
            )
        weights = np.array(lr)
        nr = float(weights @ vals["raw"])
        na = stats["actual"]["total"]
        assert path["step_sum"] <= 1.0001 * nr and path["adam_sum"] <= 1.0001 * na
        stats.update(
            gradient_length=nr,
            gradient_distance=path["step_sum"],
            adam_distance=path["adam_sum"],
            total_distance=path["motion"],
            raw_preserved=stats["raw"]["total"] / max(stats["unit"]["total"], 1e-30),
            optimizer_preserved=na / max(stats["full"]["total"], 1e-30),
            endpoint=signed[a].tolist(),
        )
        summary[a] = stats
    positive = sum(quarters)
    test = (
        positive >= 0.75 * sum(active)
        and sum(dropped) < 0.01 * sum(active)
        and min(quarters) > 0
    )
    return dict(
        contexts=proof["treated"],
        steps=n,
        active=sum(active),
        exposed=positive,
        dropped=sum(dropped),
        zeros=sum(active) - sum(r > 0 for r in units),
        quarters=quarters,
        max_error=max(errors, default=None),
        measures=summary,
        passes=test,
    ), signed


def numeric(folder, cfg, task):
    ref = c.OUT / "checks" / (folder.name + ".json")
    proof = load_json(ref)
    rec = load_json(folder / "complete.json")
    assert rec["config"] == proof["config"] == cfg
    assert proof["source"] == sha256_file(folder / "complete.json")
    assert proof["grade"] == sha256_file(folder / "rates.json")
    assert proof["program"] == sha256_file(path_check.__file__)
    assert proof["responses"] == sha256_file(folder / (proof["job"] + ".json.gz"))
    a = np.array(load_json(folder / "rates.json")[task]).reshape(-1, 2, 3)
    assert (
        len(a) == proof["n"][task]
        and (a.sum(-1) <= 1).all()
        and np.isin(a, [0, 1]).all()
    )
    return (
        (a[:, 0, 0], a[:, 1, 0], a[:, 0, 1], a[:, 1, 1]),
        proof["cases"][task],
        sha256_file(ref),
    )


def per_task(mode, reader, kind, task, seeds, movement):
    data = defaultdict(list)
    source = {}
    anchor = None
    if mode != "math":
        p, _, _, ix = read.sample_bank(task)
        right = np.stack([p.ok[q][ix] for q in read.h.PAIR[mode]])
        assert (right.astype(int).sum(0) == 1).all()
        in_front = right[0].astype(bool)
        cluster = p.cluster[ix]
    for seed in seeds:
        for a in c.ARMS:
            arm = kind + "-" + a
            folder, cfg = read.station(mode, reader, arm, seed)
            done = load_json(folder / "complete.json")
            assert cfg == done["config"] and cfg["adapter"] == done["train"]["final"]
            if mode == "math":
                rows, ids, ref = numeric(folder, cfg, task)
                cluster = np.arange(len(rows[0]))
            else:
                (views, _), contract, ids, ref = report_names.read(
                    p, ix, task, mode, reader, arm, seed, read
                )
                assert contract == (done["train"]["contract"], done["train"]["initial"])
                field = "pass" if mode == "python" else "success"
                alone, x, y = np.array(
                    [[z[field] for z in views[w]] for w in read.VIEWS], int
                )
                rows = (np.where(in_front, x, y), np.where(in_front, y, x), alone)
            if anchor is None:
                anchor = ids
            assert anchor == ids
            source[folder.name] = ref
            data[a].append(rows)
    evaluate = cross_metrics.sampler(cluster)
    arrays = {k: np.array(v).transpose(1, 0, 2) for k, v in data.items()}
    stats = {}
    gaps = {}
    wrong = {}
    for a, v in arrays.items():
        x, y = v[:2]
        primary = dict(
            front=evaluate(x), back=evaluate(y), average=evaluate((x + y) / 2)
        )
        if mode == "math":
            wrong[a] = v[3] - v[2]
            primary.update(wrong_front=evaluate(v[2]), wrong_back=evaluate(v[3]))
        else:
            primary.update(solo=evaluate(v[2]))
        gaps[a] = x - y
        primary.update(gap=evaluate(gaps[a]))
        stats[a] = primary

    def contrast(q, u):
        return (u[q + "F"] - u[q + "L"]) / 2

    first = contrast("J", gaps)
    later = contrast("K", gaps)
    dif = dict(
        J=evaluate(first),
        K=evaluate(later),
        plus=evaluate(first / 2 + later),
        minus=evaluate(first / 2 - later),
    )
    if mode == "math":
        dif.update(
            wrong_J=evaluate(contrast("J", wrong)),
            wrong_K=evaluate(contrast("K", wrong)),
        )

    def lower(k):
        return dif[k]["simultaneous6"][0]

    passed = (
        lower("J") > 5
        and min(dif["J"]["per_seed"]) > 0
        and lower("plus") > 0
        and lower("minus") > 0
        and (mode != "math" or lower("wrong_J") > 0)
    )
    return dict(
        cases=len(cluster),
        clusters=len(np.unique(cluster)),
        source=source,
        raw=stats,
        estimates=dif,
        equivalent=lower("K") > -5 and dif["K"]["simultaneous6"][1] < 5,
        response=passed,
        later_moves=movement,
    )


def summarize(mode, reader, kind, n, check):
    seeds = c.seeds(mode)[:n]
    runs = []
    refs = []
    endpoints = defaultdict(list)
    for s in seeds:
        folder, cfg, rec, sig = c.select(mode, reader, kind, s)
        for f, h in rec["files"].items():
            assert sha256_file(folder / f) == h
        stats, loss = verify_run(rec)
        runs.append(stats)
        refs.append(sig)
        for a, z in loss.items():
            endpoints[a].append(z)
    move = np.stack(endpoints["KF"])[:, 1] - np.stack(endpoints["KL"])[:, 1]
    tasks = read.SPLITS[mode] if mode != "math" else ("gsm", "svamp", "tab")
    results = {
        t: per_task(mode, reader, kind, t, seeds, bool(max(move) < 0)) for t in tasks
    }
    doc = dict(
        protocol=c.LOCK,
        reader=reader,
        kind=kind,
        mode=mode,
        seeds=list(seeds),
        source=sha256_file(__file__),
        plans=refs,
        exposure=runs,
        valid=all(r["passes"] for r in runs),
        tests=results,
        later=move.tolist(),
    )
    path = c.OUT / f"{mode}_{reader}_{kind}_{n}.json"
    if not check and not path.exists():
        save_json(path, doc)
    assert load_json(path) == doc
    print(
        mode,
        reader,
        kind,
        n,
        doc["valid"],
        {k: v["response"] for k, v in results.items()},
    )


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("mode", choices=c.MODES)
    cli.add_argument("reader", choices=c.READERS)
    cli.add_argument("kind", choices=c.STAGES)
    cli.add_argument("n", type=int, choices=[1, 3])
    cli.add_argument("--check", action="store_true")
    summarize(**vars(cli.parse_args()))
