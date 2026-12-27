"""Bounded target calibration vs measuring and choosing policies on the same problems.

All input scores are archived calls. Calibration sees a single fixed hashed
rotation. An evaluation mean over rotations estimates one randomized call.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations
import argparse

import numpy as np
from tiebench import hx, save_json, sha256_file

from . import REPORT, ROOT
from .competition import FIXED, TEST
from .four_transfer import SOURCE
from .reliability import fit, outcomes, select
from .report_reliability import loaded, get_inputs, votes

BUDGETS = (32, 64, 128)
TRIALS = 256
SEEDS = (140601, 140602, 140603)
PLAN = ROOT / "prereg/v4_target_trial.md"


def splits(cluster, grouped=False, sizes=BUDGETS, trials=TRIALS, random_state=141711):
    """Exact counts, nested budgets, exclusion of partially observed groups."""
    cl, ids = np.unique(cluster, return_inverse=True)
    n = len(cluster)
    assert 0 < min(sizes) <= max(sizes) < n
    rng = np.random.default_rng(random_state)
    blocks = [np.flatnonzero(ids == j) for j in range(len(cl))]
    for rep in range(trials):
        if grouped:
            perm = np.concatenate([rng.permutation(blocks[i]) for i in rng.permutation(len(blocks))])
        else:
            perm = rng.permutation(n)
        for size in sizes:
            cal = perm[:size]
            test = perm[size:]
            if grouped:
                test = test[~np.isin(ids[test], ids[cal])]
            if not len(test):
                raise ValueError("empty test population")
            yield rep, size, cal, test


def priority(data, order):
    """Execute candidates in order. Count attempts through first feasible or exhaustion."""
    order = np.asarray(order)
    assert sorted(order) == list(range(len(data.names)))
    v = data.feasible[:, order]
    ix = v.argmax(1)
    calls = np.where(v.any(1), ix + 1, len(order))
    return data.passed[np.arange(len(ix)), order[ix]], calls


def rank(names, score):
    return sorted(range(len(names)), key=lambda i: (-score[i], names[i]))


@dataclass(frozen=True)
class Policy:
    pilot: np.ndarray
    evaluate: np.ndarray
    proposals: np.ndarray
    reads: float


def fixed_menu(training, old, target, voting):
    assert target.names == training.names
    params = fit(training, old)
    table = outcomes(target, params)
    n = len(target.rotation)
    full = np.full(n, len(target.names))
    menu = {}
    baseline, costs = priority(target, rank(target.names, params["accuracy"]))
    np.testing.assert_array_equal(table["rank"], baseline)
    menu["rank"] = Policy(baseline, baseline, costs, 0)
    menu["raw"] = Policy(table["random_raw"], table["average_raw"], full, 1)
    for name in ("weighted", "vote"):
        if name in voting:
            menu[name] = Policy(voting[name], voting[name], full, 0)
    for name in ("center", "logistic"):
        menu["source_" + name] = Policy(table["random_" + name], table["average_" + name], full, 1)
    wide = tuple(menu)
    for i, order in enumerate(
        permutations(sorted(range(len(target.names)), key=target.names.__getitem__))
    ):
        values, calls = priority(target, order)
        menu[f"priority{i:02d}"] = Policy(values, values, calls, 0)
    return menu, dict(binary=("rank", "raw"), wide=wide, orders=tuple(menu))


def choose(menu, names, cal):
    """First maximizer on calibration outcomes. No held-out success label enters."""
    return max(names, key=lambda name: menu[name].pilot[cal].sum())


def fixed_result(policy, test):
    return dict(
        score=float(policy.evaluate[test].mean()),
        calls=float(policy.proposals[test].mean()),
        reads=float(policy.reads),
    )


def calibrated(current, old, test, cal):
    params = fit(current.subset(cal), old.subset(cal))
    data = current.subset(test)
    trial = {}
    choices = select(data.names, data.scores, data.feasible, params)
    for name in ("rank", "prior", "add", "shift", "center", "logistic"):
        idx = choices[name]
        outcomes_by_draw = data.passed[np.arange(len(test)), idx]
        if name in ("rank", "prior"):
            field = "accuracy" if name == "rank" else "odds"
            correct, costs = priority(data, rank(data.names, params[field]))
            np.testing.assert_array_equal(outcomes_by_draw, correct)
            calls, reads = costs.mean(), 0
        else:
            calls, reads = len(data.names), 1
        trial["target_" + name] = dict(
            score=float(outcomes_by_draw.mean()), calls=float(calls), reads=float(reads)
        )
    return trial


def replay_one(ready, old, new, cal, test):
    menu, options = ready
    out = {k: fixed_result(menu[k], test) for k in options["wide"]}
    out.update(calibrated(new, old, test, cal))
    decisions = {}
    for key, names in options.items():
        win = choose(menu, names, cal)
        label = "try_" + key
        out[label] = fixed_result(menu[win], test)
        decisions[key] = win
        optimum = max(float(menu[k].evaluate[test].mean()) for k in names)
        out[label]["in_menu_max"] = optimum
        out[label]["regret"] = optimum - out[label]["score"]
        assert out[label]["regret"] > -1e-9
    for k, entry in out.items():
        for alt in ("raw", "rank", "try_binary", "try_wide", "try_orders"):
            entry["vs_" + alt] = entry["score"] - out[alt]["score"]
    return out, decisions


def summarize(scores, scale=100):
    a = np.asarray(scores, float) * scale
    assert a.ndim == 2 and np.isfinite(a).all()
    avg = a.mean(0)
    return dict(
        mean=float(avg.mean()),
        per_seed=a.mean(1).tolist(),
        split_p05_p95=np.quantile(avg, [0.05, 0.95]).tolist(),
        mc_se=float(np.std(avg, ddof=1) / np.sqrt(len(avg))) if len(avg) > 1 else None,
    )


def summarize_series(store):
    summaries = {}
    for (m, method, metric), values in store.items():
        out = summaries.setdefault(m, {}).setdefault(method, {})
        out[metric] = summarize(values, 1 if metric in ("reads", "calls") else 100)
        if m != "gr8" and metric in ("score", "vs_rank", "vs_raw", "vs_try_wide"):
            delta = values - store["gr8", method, metric]
            out["change_" + metric] = summarize(delta)
    return summaries


def experiment(cluster, slates, voting, trials=TRIALS, sizes=BUDGETS):
    assert slates
    prepared = []
    members = tuple(slates[0][0])
    for training, target in slates:
        assert tuple(training) == tuple(target) == members and "gr8" in members
        ready = {}
        for m in members:
            assert np.array_equal(target[m].rotation, target["gr8"].rotation)
            assert np.array_equal(target[m].passed[:, 1:], target["gr8"].passed[:, 1:])
            assert np.array_equal(target[m].feasible[:, 1:], target["gr8"].feasible[:, 1:])
            ready[m] = fixed_menu(training[m], training["gr8"], target[m], voting.get(m, {}))
        prepared.append((ready, target))
    results = {}
    for grouped in (False, True):
        if grouped and len(np.unique(cluster)) == len(cluster):
            continue
        entries = {b: defaultdict(lambda: np.full((len(prepared), trials), np.nan)) for b in sizes}
        counts = {b: defaultdict(Counter) for b in sizes}
        held = {b: [] for b in sizes}
        groups = {b: [] for b in sizes}
        masks = {b: [] for b in sizes}
        for rep, b, cal, test in splits(cluster, grouped, sizes, trials):
            held[b].append(len(test))
            groups[b].append(len(np.unique(cluster[test])))
            masks[b].append(hx([cal.tolist(), test.tolist()]))
            for j, (ready, target) in enumerate(prepared):
                for m in members:
                    info, decisions = replay_one(ready[m], target["gr8"], target[m], cal, test)
                    for kind, key in decisions.items():
                        counts[b][f"{m}_{kind}"][key] += 1
                    for method, record in info.items():
                        for metric, value in record.items():
                            entries[b][m, method, metric][j, rep] = value
        block = {}
        for b in sizes:
            block[b] = dict(
                stats=summarize_series(entries[b]),
                choices=dict(counts[b]),
                evaluation_rows=summarize([held[b]], 1),
                evaluation_groups=summarize([groups[b]], 1),
                assignments=hx(masks[b]),
                target_budget=dict(
                    graded_proposals=b * (3 + len(members)),
                    generated=b * (3 + len(members)),
                    reader_calls=b * len(members),
                    per_lineup_grade_upper_bound=4 * b,
                    per_lineup_reader_calls=b,
                    additional_calls_per_replacement=b,
                ),
            )
        results["group" if grouped else "item"] = block
    return results


def report(name, reader, n):
    task, src, p, signals, meta = get_inputs(name)
    voting = {m: votes(p, [m, *FIXED], signals, src) for m in TEST[task]} if signals else {}
    assert name in SOURCE and n in (1, 3)
    seeds = SEEDS[:n]
    panels = []
    records = {}
    for seed in seeds:
        tr, te, proof = loaded(name, task, src, p, reader, "set", seed)
        panels.append((tr, te))
        records[seed] = proof
    data = experiment(p.cluster, panels, voting)
    output = dict(
        plan=sha256_file(PLAN),
        name=name,
        reader=reader,
        seeds=seeds,
        source=meta,
        records=records,
        source_labeled_problems=len(src.rows),
        trials=TRIALS,
        budgets=BUDGETS,
        results=data,
    )
    label = f"{name}_{reader}_{n}s"
    save_json(REPORT / "target_trial" / (label + ".json"), output, overwrite=True)
    for k, table in data.items():
        for b, row in table.items():
            for m, est in row["stats"].items():
                print(
                    name,
                    k,
                    b,
                    m,
                    {
                        key: round(est[key]["score"]["mean"], 3)
                        for key in (
                            "rank",
                            "raw",
                            "source_center",
                            "target_center",
                            "try_wide",
                            "try_orders",
                        )
                    },
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SOURCE)
    p.add_argument("reader")
    p.add_argument("--n", type=int, choices=(1, 3), default=1)
    report(**vars(p.parse_args()))
