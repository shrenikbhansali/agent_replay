"""Paired changes on GenSelect, MATH and reserved repair lists.

The 140102 permutation pilot can be checked without seeing the new factorial
or either transfer bank. All tests require complete, unrecovered metadata.
"""

import argparse

import numpy as np
from tiebench import load_json, sha256_file, save_json
from . import REPORT, RUN
from .pass_exchange import CELLS, BANK, PRE, PLAN, SEEDS, options, compare
from .report_public import check

EARLY = ("original", "ties", "unique")
MEASURES = ("released", "wf", "wl", "average", "gap", "mass_gap", "tied", "tied_teacher")
FIELDS = ("seed", "order", "init", "n", "steps", "lr", "batch", "micro", "rank")


def contrasts(z):
    if set(z) == set(EARLY):
        o, t, u = [z[a] for a in EARLY]
        return {**z, "T-O": t - o, "U-O": u - o, "T-U": t - u}
    assert set(z) == set(CELLS)
    o, m, c, b = [z[a] for a in CELLS]
    return {
        **z,
        "index": (o + b - c - m) / 2,
        "solution": (o + m - c - b) / 2,
        "display": (o + c - m - b) / 2,
        "O-C": o - c,
        "M-B": m - b,
        "O-M": o - m,
        "C-B": c - b,
        "O-B": o - b,
        "M-C": m - c,
    }


def draws(cluster, attempts=10000, rng_seed=142601):
    """Use the same resampled clusters and fits across all outcomes in a panel."""
    labels, idx = np.unique(cluster, return_inverse=True)
    n = len(labels)
    assert n > 1
    rng = np.random.default_rng(rng_seed)
    probs = np.full(n, 1 / n)
    weights = rng.multinomial(n, probs, size=attempts).astype(float)
    denom = weights @ np.bincount(idx)
    sw = {k: rng.multinomial(k, np.full(k, 1 / k), size=attempts) / k for k in range(1, 4)}

    def calc(inputs):
        matrix = np.stack(list(inputs.values())).astype(float)
        methods, seeds, items = matrix.shape
        assert items == len(cluster) and seeds in sw and np.isfinite(matrix).all()
        compact = np.array([np.bincount(idx, weights=row) for row in matrix.reshape(-1, items)])
        total = (weights @ compact.T).reshape(attempts, methods, seeds)
        reps = (total * sw[seeds][:, None, :]).sum(2) / denom[:, None]
        point = dict(zip(inputs, matrix.mean(2) * 100, strict=True))
        boot = dict(zip(inputs, 100 * reps.T, strict=True))
        if "index" in point:
            for table in (point, boot):
                table["index_excess"] = np.abs(table["index"]) - np.maximum(
                    np.abs(table["display"]), np.abs(table["solution"])
                )
            # The aggregate comparison uses the magnitude of each mean contrast.
            by_seed = point["index_excess"].tolist()
            out = {
                "index_excess": dict(
                    point=float(
                        abs(point["index"].mean())
                        - max(abs(point["display"].mean()), abs(point["solution"].mean()))
                    ),
                    per_seed=by_seed,
                )
            }
        else:
            out = {}
        for a, x in point.items():
            r = out.setdefault(a, dict(point=float(x.mean()), per_seed=x.tolist()))
            l, a1, a2, u = np.percentile(boot[a], [1.25, 2.5, 97.5, 98.75])
            r.update(ci95=[a1, a2], ci975=[l, u])
        return out

    return calc


def summarize(series, cluster, keys, trials=10000):
    # Each series[arm][metric] contains one vector per paired fit.
    calculator = draws(cluster, attempts=trials)
    result = {}
    for k in keys:
        arrays = {a: np.asarray(vals[k], dtype=float) for a, vals in series.items()}
        for label, rec in calculator(contrasts(arrays)).items():
            result.setdefault(label, {})[k] = rec
    return result


def lists(reader, seeds, pilot=False):
    assert sha256_file(PLAN) == PRE
    manifest = load_json(BANK / "manifest.json")
    for name in ("train", "test_uniq", "test_ties"):
        assert sha256_file(BANK / (name + ".json")) == manifest[name + "_sha256"]
    train, u, t = [load_json(BANK / (name + ".json")) for name in ("train", "test_uniq", "test_ties")]
    ids = lambda items: [x["problem_hash"] for x in items]
    assert not set(ids(train)) & set(ids(u + t))
    assert len(u) == len(set(ids(u))) == 400 and len(t) == 200
    assert all(len(x["pass_idxs"]) == 1 for x in u)
    assert all(len(x["pass_idxs"]) > 1 for x in t)
    arms = EARLY if pilot else tuple(CELLS)
    series = {a: {k: [] for k in MEASURES} for a in arms}
    bills = {}
    for seed in seeds:
        ss = {}
        refs = {}
        params = []
        for a in arms:
            z, info, link = check(reader, a, seed, "pilot", u, t)
            assert link["receipt"] == "complete.json"
            file = RUN / "gs" / "pilot" / f"{reader}_{a}_{seed}" / "training.json"
            fit = load_json(file)
            assert all(fit[k] == info[k] for k in ("args", "stats", "meta"))
            if a not in EARLY:
                assert fit["pairing"] == info["pairing"] and sha256_file(file) == info["training_sha"]
            link["training"] = sha256_file(file)
            ss[a] = info
            refs[a] = link
            common = {k: info["stats"][k] for k in FIELDS}
            params.append((info["meta"], common))
            assert params[-1] == params[0] and common["init"]
            for k in MEASURES:
                series[a][k].append(z[k])
        b = dict(meta=params[0][0], fit=params[0][1], sources=refs)
        if not pilot:
            proof = ss["move"]["pairing"]
            for a, s in ss.items():
                assert a == "original" or s["pairing"] == proof
                compare(proof, a, s)
            b["pairing"] = proof
        bills[str(seed)] = b
    stats = summarize(series, ids(u), [k for k in MEASURES if not k.startswith("tied")])
    tied = summarize(series, ids(t), ["tied", "tied_teacher"])
    for a in stats:
        stats[a].update(tied[a])
    return dict(
        reader=reader,
        seeds=list(seeds),
        plan=PRE,
        arms=list(arms),
        training=options(train),
        pilot=pilot,
        draws=10000,
        boot="problem x paired seed",
        bills=bills,
        items=[len(u), len(t)],
        clusters=[len(set(ids(u))), len(set(ids(t)))],
        overlap=len(set(ids(u)) & set(ids(t))),
        stats=stats,
    )


def math_panel(data):
    from .math_transfer import assignment
    from .math_select import read_solvers, baseline
    from .report_math import check_one
    from .report_competition import evaluate

    spec, models = assignment()
    reader, seeds = data["reader"], data["seeds"]
    rows, bank, _, refs = read_solvers(False, models, include_text=True)
    assert all(v == spec["sources"][k] for k, v in refs.items())
    cluster = [r["id"] for r in rows]
    assert len(set(cluster)) == len(cluster) == spec["reserved_n"] == 480
    old, *changes = spec["alternatives"]
    comparisons = {}
    series = {a: {} for a in CELLS}
    refs_by = {}
    view = None
    for m in spec["alternatives"]:
        names = [m, *spec["partners"]]
        comparisons[m] = {
            k: float(100 * arr.mean()) for k, arr in baseline(bank, spec["rank"], names).items()
        }
    for a in CELLS:
        for seed in seeds:
            prob, bill = check_one(reader, a, seed, rows, bank, refs, spec)
            assert bill["training"]["receipt"] == data["bills"][str(seed)]["sources"][a]["sha"]
            prompt = {k: v[2] for k, v in bill["bill"].items()}
            if view is None:
                view = prompt
            assert view == prompt
            refs_by[f"{seed}_{a}"] = bill
            for mask in (False, True):
                mode = "masked" if mask else "free"
                gaps = {}
                for m in spec["alternatives"]:
                    names = [m, *spec["partners"]]
                    ok = np.array([[r["ok"] for r in bank[n]] for n in names], int).T
                    valid = np.array([[r["valid"] for r in bank[n]] for n in names], int).T
                    values = evaluate(prob[m], valid, ok, names, mask)
                    for key in ("average", "pooled", "slot0", "slot3", "gap03"):
                        series[a].setdefault(f"{mode}_{m}_{key}", []).append(values[key])
                    gaps[m] = values["gap03"]
                for m in changes:
                    series[a].setdefault(f"{mode}_{m}_return", []).append(gaps[m] - gaps[old])
                series[a].setdefault(mode + "_return", []).append(
                    np.mean([gaps[m] - gaps[old] for m in changes], axis=0)
                )
    return dict(
        items=len(rows),
        costs=refs_by,
        comparison=comparisons,
        old=old,
        changes=changes,
        stats=summarize(series, cluster, series["original"]),
    )


def extra_panel(data):
    from .gs_intervene import read, checked

    panel = read()
    series = {a: {} for a in CELLS}
    links = {}
    prompt = None
    for a in CELLS:
        for seed in data["seeds"]:
            values, text, ref = checked(data["reader"], a, seed, panel)
            if prompt is None:
                prompt = text
            assert text == prompt
            links[f"{seed}_{a}"] = ref
            for pos in ("first", "last", "gap", "mean"):
                for metric in ("old", "new", "gain", "broken"):
                    series[a].setdefault(f"{pos}_{metric}", []).append(values[pos][metric])
    return dict(
        items=len(panel),
        costs=links,
        stats=summarize(series, [r["id"] for r in panel], series["original"]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=("o37", "qwen3"))
    p.add_argument("--n", type=int, choices=range(1, 4), default=1)
    p.add_argument("--panel", choices=("pilot", "lists", "math", "extra"), default="lists")
    a = p.parse_args()
    pilot = a.panel == "pilot"
    assert not pilot or a.n == 1
    data = lists(a.reader, SEEDS[: a.n], pilot)
    if a.panel in ("math", "extra"):
        output = (math_panel if a.panel == "math" else extra_panel)(data)
        data[a.panel] = output
        measure = "free_return" if a.panel == "math" else "gap_gain"
    else:
        output = data
        measure = "gap"
    path = REPORT / "gs" / "exchange" / f"{a.reader}_{a.panel}_{a.n}s.json"
    save_json(path, data, overwrite=True)
    print(path, measure)
    for label, metrics in output["stats"].items():
        z = metrics[measure]
        print(label, *(round(x, 2) for x in [z["point"], *z["ci975"]]))


if __name__ == "__main__":
    main()
