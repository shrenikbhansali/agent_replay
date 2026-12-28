"""Estimate where a constrained order effect enters greedy decision making."""

from argparse import ArgumentParser
import numpy as np
from tiebench import save_json, load_json, sha256_file
from . import tree_data as d, tree_metrics as m, tree_score as fit
from . import cross_metrics as cm


def fetch(mode, reader, arm, seed):
    loc = fit.destination(mode, reader, arm, seed)
    checked = load_json(loc)
    folder, study, cfg = fit.contract(mode, reader, arm, seed)
    manifest = folder / "complete.json"
    assert checked["config"] == cfg and checked["source"] == sha256_file(manifest)
    record = load_json(manifest)
    assert (
        record["config"] == cfg
        and record["job"] == checked["producer"] != checked["verifier"]
    )
    data = {}
    for task, r in checked["tasks"].items():
        assert r == record["tasks"][task]["measured"]
        assert r["alignment"]["identical"] == 0
        data[task] = fit.read(folder, task, record)[0]
    return data, dict(
        digest=sha256_file(loc),
        **checked["trained"],
        prior_match=checked["prior_match"],
    )


def signed(estimate):
    return (
        len(estimate["per_seed"]) == 3
        and min(estimate["per_seed"]) > 0
        and estimate["simultaneous6"][0] > 0
    )


def summarize(cluster, a, p, q, pair):
    measure = cm.sampler(cluster)
    g = m.contrasts((p, q))
    vals = {k: measure(d) for k, d in g.items()}
    tests = dict(greedy=g["HH"], heading_larger=g["heading"] - g["body"])
    for k in ("SS", "W", "chooseSS", "chooseW"):
        tests["retain_" + k] = g["HH"] / 2 - g[k]
        tests["lower_" + k] = g["HH"] / 2 + g[k]
    stats = {k: measure(d) for k, d in tests.items()}
    ok = {k: signed(v) for k, v in stats.items()}
    under_half = {
        k: ok["retain_" + k] and ok["lower_" + k]
        for k in ("SS", "W", "chooseSS", "chooseW")
    }
    primary = None
    if pair == "Whole":
        primary = ok["greedy"] and under_half["SS"] and under_half["W"]
    elif pair in ("P9", "P15"):
        for k in ("HH", "SS", "W"):
            stats["direction_" + k] = measure(
                g[k] if pair == "P9" and k == "HH" else -g[k]
            )
            ok["direction_" + k] = signed(stats["direction_" + k])
        primary = all(ok["direction_" + k] for k in ("HH", "SS", "W"))
    by_arm = {}
    for name, prob in zip(("F", "L"), (p, q), strict=True):
        by_arm[name] = {}
        for k, v in prob.items():
            if k == "H":
                continue
            metrics = m.by_grade(v, a)
            by_arm[name][k] = {j: measure(x) for j, x in metrics.items()}
            by_arm[name][k]["gap"] = measure(m.difference(v))
    return dict(
        n=len(a),
        clusters=len(set(cluster)),
        effect=vals,
        tests=stats,
        passed=ok,
        under_half=under_half,
        primary=primary,
        accuracy=by_arm,
    )


def report(mode, reader, pair, n):
    seeds = d.design(pair).SEEDS[:n]
    detail = {}
    store = {}
    jobs = {}
    train = {}
    for seed in seeds:
        training = []
        initial = None
        for slot in ("F", "L"):
            arm = pair + slot
            panels, job = fetch(mode, reader, arm, seed)
            if initial is None:
                initial = job["initial"]
            assert initial == job["initial"]
            tag = arm + "_" + str(seed)
            jobs[tag] = job
            detail[tag] = {}
            for task, cells in panels.items():
                prob, rec = m.describe(cells, arm)
                detail[tag][task] = rec
                if task == "train":
                    training.append(prob)
                else:
                    row = store.setdefault(task, {}).setdefault(slot, {})
                    for k, v in prob.items():
                        row.setdefault(k, []).append(v)
        train[str(seed)] = {
            k: float(100 * v.mean()) for k, v in m.contrasts(training).items()
        }
    results = {}
    for task, z in store.items():
        a, clusters = d.targets(task)
        p, q = [{k: np.stack(v) for k, v in z[hand].items()} for hand in ("F", "L")]
        assert p["SS"].shape == q["SS"].shape == (n, len(a), 2)
        results[task] = summarize(clusters, a, p, q, pair)
    return dict(
        mode=mode,
        reader=reader,
        pair=pair,
        seeds=list(seeds),
        plan=d.PLAN,
        implementation=[sha256_file(t) for t in (__file__, m.__file__, cm.__file__)],
        jobs=jobs,
        training=training_table(train),
        details=detail,
        results=results,
    )


def training_table(train):
    keys = next(iter(train.values())).keys()
    return dict(
        fits=train,
        mean={k: float(np.mean([r[k] for r in train.values()])) for k in keys},
    )


def main(mode, reader, pair, n, check):
    doc = report(mode, reader, pair, n)
    out = d.VISIBLE / f"{mode}_{reader}_{pair}_{n}s.json"
    if not check:
        save_json(out, doc)
    assert load_json(out) == doc
    for t, v in doc["results"].items():
        print(
            t,
            reader,
            pair,
            n,
            v["primary"],
            {k: round(w["point"], 3) for k, w in v["effect"].items()},
        )
    print(sha256_file(out))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=d.hd.SPLITS)
    p.add_argument("reader", choices=d.hd.READERS)
    p.add_argument("pair", choices=d.PAIRS)
    p.add_argument("n", type=int, choices=(1, 3))
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
