"""Audit payoff over a feasible fallback, with source-only and cross-fitted calibration."""

import argparse
from collections import defaultdict, Counter
import numpy as np
from tiebench import save_json, sha256_file, hx
from . import REPORT
from .banks import load_panel
from .competition import FIXED, TEST
from .four_transfer import SOURCE, load_target
from .report_competition import load_run, as_stats, evaluate, fixed_baselines
from .reliability import slate, fit, crossfit, outcomes
from . import result_vote


def votes(panel, names, signals, source=None):
    """Use disjoint source scores or other clusters. No target answer breaks ties."""
    result = {"vote": np.zeros(len(panel.rows)), "weighted": np.zeros(len(panel.rows))}
    for g in np.unique(panel.cluster):
        test = panel.cluster == g
        acc = {
            m: float(source.ok[m].mean() if source is not None else panel.ok[m][~test].mean())
            for m in names
        }
        rank = sorted(names, key=lambda m: (-acc[m], m))
        for i in np.flatnonzero(test):
            cand = [m for m in rank if signals[m][i] is not None] or rank[:1]
            count = Counter(signals[m][i] for m in cand)
            weight = Counter()
            for m in cand:
                weight[signals[m][i]] += acc[m]
            for k, d in [("vote", count), ("weighted", weight)]:
                selected = max(cand, key=lambda m: d[signals[m][i]])
                result[k][i] = panel.ok[selected][i]
    return result


def get_inputs(name, strict=False, no_vote=False):
    task = SOURCE.get(name, name)
    assert task in TEST
    src = load_panel(task, models=FIXED + TEST[task])
    target = name in SOURCE
    p = load_target(name) if target else src
    if strict:
        assert target and task == "bird"
        p = p._replace(ok={m: np.array([int(v["strict"]) for v in r]) for m, r in p.by_model.items()})
    signals = None if no_vote or task != "bird" else result_vote.load(name, p)
    meta = dict(
        source=src.hashes,
        target=p.hashes,
        n=len(p.rows),
        clusters=len(set(p.cluster)),
        votes=sha256_file(result_vote.cache(name)[1]) if signals else None,
        strict=strict,
    )
    return task, src, p, signals, meta


def loaded(name, task, src, p, reader, arm, seed):
    record = {}
    source, a = load_run("screen", task, reader, arm, seed, src)
    record["source"] = a
    if name != task:
        target, b = load_run("xfer-" + name, task, reader, arm, seed, p)
        record["target"] = b
    else:
        target = source
    calibration = {m: slate(src, [m, *FIXED], source[m]) for m in TEST[task]}
    evaluation = {m: slate(p, [m, *FIXED], target[m]) for m in TEST[task]}
    return calibration, evaluation, record


def fixed_priority(current, old):
    # Inherit the predecessor's position even on exact ties of validation score.
    order = sorted(range(len(old.names)), key=lambda i: (-old.passed[:, i].mean(), old.names[i]))
    out = np.zeros(len(current.passed), int)
    for i in order[::-1]:
        out = np.where(current.feasible[:, i], current.passed[:, i], out)
    return out


def calculate(name, reader, arms, seeds, *, strict=False, no_vote=False, both=True):
    task, src, p, signals, meta = get_inputs(name, strict, no_vote)
    target = name in SOURCE
    grades = load_target(name) if strict else p

    def choose(source, member):
        return {m: float(source.ok[m].mean()) for m in (member, *FIXED)}

    base = {}
    fallback = {}
    for m in TEST[task]:
        names = [m, *FIXED]
        b, ref = fixed_baselines(p, m)
        x = {k: v for k, v in ref.items() if k not in ("crossfit_fallback", "crossfit_solo")}
        if signals:
            x.update(votes(p, names, signals, src if target else None))
        if target:
            order = sorted(names, key=lambda k: (-src.ok[k].mean(), k))
            b["source_priority"] = order
            x["source_single"] = p.ok[order[0]]
        b["solved"] = {k: int(v.sum()) for k, v in x.items()}
        b["calibration"] = choose(src, m)
        b.pop("best")
        base[m] = b
        fallback[m] = x
    store = defaultdict(list)
    records = {}
    for seed in seeds:
        views = {}
        fits = []
        for a in arms:
            actual = 140601 if a in ("base", "verify_base") else seed
            tr, te, record = loaded(name, task, src, grades, reader, a, actual)
            if strict:
                te = {m: slate(p, s.names, s.scores) for m, s in te.items()}
            records[f"{a}_{actual}"] = record
            key = record["source"]
            if key["stats"]:
                fits.append((key["fit"], key["stats"]["init"]))
            stats = {}
            for m in TEST[task]:
                v = {}
                for level in ("one", "all") if both and not a.startswith("verify") else ("one",):
                    if target:
                        f = fit(tr[m], tr["gr8"], level=level)
                        preds = outcomes(te[m], f)
                        record.setdefault("adjustment", {}).setdefault(m, {})[level] = {
                            k: z.tolist() for k, z in f.items()
                        }
                    else:
                        preds, params = crossfit(te[m], te["gr8"], p.cluster, level)
                        record.setdefault("folds", {}).setdefault(m, {})[level] = hx(params)
                    if level == "one":
                        v.update(preds)
                    else:
                        for k in (
                            "average_center",
                            "average_logistic",
                            "pooled_center",
                            "pooled_logistic",
                        ):
                            v["all_" + k] = preds[k]
                if target:
                    v["inherited"] = fixed_priority(te[m], tr["gr8"])
                    assert np.array_equal(v["rank"], fixed_priority(te[m], tr[m]))
                s = te[m]
                for masked in (False, True):
                    pure = evaluate(s.scores, s.feasible, s.passed, s.names, masked)
                    label = "mask" if masked else "free"
                    for key in [
                        "average",
                        "pooled",
                        "slot0",
                        "slot1",
                        "slot2",
                        "slot3",
                        "gap03",
                        "designated_rate",
                        "consistency",
                    ]:
                        v[label + "_" + key] = pure[key]
                assert np.array_equal(v["mask_average"], v["average_raw"])
                if not target:
                    assert np.array_equal(
                        v["rank"], fixed_baselines(p, list(s.names)[0])[1]["crossfit_fallback"]
                    )
                v.update(fallback[m])
                for method in [
                    "average_raw",
                    "average_center",
                    "average_logistic",
                    "pooled_raw",
                    "average_shift",
                    "average_add",
                ]:
                    for k in ["rank", "prior", "best_fixed_fallback", "vote", "weighted", "inherited"]:
                        if k in v:
                            v[method + "_vs_" + k] = v[method] - v[k]
                v["center_gain"] = v["average_center"] - v["average_raw"]
                v["logistic_gain"] = v["average_logistic"] - v["average_raw"]
                stats[m] = v
            for m, x in stats.items():
                for k, z in x.items():
                    store[a, m, k].append(z)
                    if m != "gr8" and k in stats["gr8"]:
                        store[a, m, "gain_" + k].append(np.asarray(z, float) - stats["gr8"][k])
            views[a] = stats
        assert all(v == fits[0] for v in fits)
        if {"first", "last"}.issubset(arms):
            for m in TEST[task][1:]:
                for k in ("free_gap03", "mask_gap03"):
                    values = [views[a][m][k] - views[a]["gr8"][k] for a in ("first", "last")]
                    store["contrast", m, k].append((values[0] - values[1]) / 2.0)
    series = {k: np.array(v, float) for k, v in store.items()}
    metrics = {}
    for (a, m, k), entry in as_stats(series, p.cluster).items():
        metrics.setdefault(a, {}).setdefault(m, {})[k] = entry
    record = dict(
        name=name,
        arms=arms,
        reader=reader,
        seeds=seeds,
        source=meta,
        records=records,
        baselines=base,
        stats=metrics,
    )
    return record, series, p.cluster


def pooled_sql(reader, arm, seeds, strict=False):
    """Paired reader seeds and independent database resampling within each SQL domain."""
    groups = []
    refs = {}
    for name in ("spider", "public_bird"):
        record, series, cluster = calculate(name, reader, [arm], seeds, strict=strict)
        refs[name] = hx(record)
        groups.append((series, cluster))
    rng = np.random.default_rng(140661)
    n = 10000
    sw = rng.multinomial(len(seeds), [1 / len(seeds)] * len(seeds), size=n) / len(seeds)
    points = defaultdict(list)
    samples = defaultdict(list)
    for series, cluster in groups:
        u, ix = np.unique(cluster, return_inverse=True)
        w = rng.multinomial(len(u), [1 / len(u)] * len(u), size=n)
        norm = w @ np.bincount(ix)
        onehot = np.eye(len(u))[ix]
        for (_, m, k), arr in series.items():
            if k not in (
                "average_raw",
                "rank",
                "average_center",
                "vote",
                "weighted",
                "average_raw_vs_rank",
                "gain_average_raw_vs_rank",
                "average_center_vs_rank",
                "gain_average_center_vs_rank",
                "center_gain",
                "gain_center_gain",
                "average_raw_vs_vote",
                "gain_average_raw_vs_vote",
            ):
                continue
            points[m, k].append(100 * arr.mean(1))
            samples[m, k].append(100 * ((w @ (arr @ onehot).T) * sw).sum(1) / norm)
    stats = {}
    for (m, k), arr in points.items():
        mean = np.mean(arr, 0)
        b = np.mean(samples[m, k], 0)
        stats.setdefault(m, {})[k] = dict(
            point=float(mean.mean()), by_seed=mean.tolist(), ci95=np.percentile(b, [2.5, 97.5]).tolist()
        )
    return dict(reader=reader, arm=arm, seeds=seeds, sources=refs, stats=stats, strict=strict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=(*SOURCE, *TEST, "both_sql"))
    parser.add_argument("reader")
    parser.add_argument("--arms", default="set,verify")
    parser.add_argument("--seeds", default="140601")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--no-vote", action="store_true")
    args = parser.parse_args()
    arms = args.arms.split(",")
    seeds = list(map(int, args.seeds.split(",")))
    assert len(set(seeds)) == len(seeds) and len(set(arms)) == len(arms)
    if args.name == "both_sql":
        assert len(arms) == 1 and not args.no_vote
        record = pooled_sql(args.reader, arms[0], seeds, args.strict)
    else:
        record, _, _ = calculate(
            args.name, args.reader, arms, seeds, strict=args.strict, no_vote=args.no_vote
        )
    suffix = ("_strict" if args.strict else "") + ("_prelim" if args.no_vote else "")
    label = f"{args.name}_{args.reader}_{'-'.join(arms)}_{len(seeds)}s{suffix}"
    save_json(REPORT / "reliability" / (label + ".json"), record, overwrite=True)
    metrics = {arms[0]: record["stats"]} if args.name == "both_sql" else record["stats"]
    for a in arms:
        for m, vals in metrics[a].items():
            print(
                a,
                m,
                {
                    k: round(vals[k]["point"], 2)
                    for k in (
                        "average_raw",
                        "average_center",
                        "rank",
                        "vote",
                        "gain_average_raw_vs_rank",
                    )
                    if k in vals
                },
            )
