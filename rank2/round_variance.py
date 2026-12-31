"""Analytic affine-layout variation on previously fitted, fixed 16-system panels.

CLI: rank2/cpu.sh python3 -B -m rank2.round_variance primary
     rank2/cpu.sh python3 -B -m rank2.round_variance common

The CLI reopens the exact readers of round_primary and round_fit respectively.
Only aggregate statistics are emitted. The menu coordinate is the historical
position frozen in each panel, never a new ranking on assessment. See exposure.md
sections 1 and 6 for the finite-population identities.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import sqrt
import argparse
import json
import os
from pathlib import Path

import numpy as np

from rank2 import exposure, rounds

ROOT = Path(__file__).resolve().parents[1]
MENU = np.asarray(exposure.MENUS16, dtype=np.intp)
NAMES = ("P", "H", "P-H", "J_a", "J_b", "J_a-J_b")
PERIODS = ("history", "assessment")
CONTRASTS = {"P-H", "J_a-J_b"}
SCALE = 100.0
ZERO_SD = 1.e-11  # points, for degenerate normalized correlations only
TOLERANCE = 1.e-5  # points, prior payoff() cached grade arrays as float32


def _check(value, reference):
    if not np.allclose(value, reference, rtol=0., atol=TOLERANCE):
        raise ValueError(("promoted result mismatch", value, reference))


@lru_cache(None)
def _incidence(degree):
    """One row per face, one column per quartet, float64 sparse inclusion."""
    from scipy.sparse import csr_matrix
    lookup = {s: j for j, s in enumerate(combinations(range(16), degree))}
    faces = np.asarray([[lookup[v] for v in combinations(s, degree)]
                        for s in exposure.MENUS16])
    return csr_matrix((np.ones(faces.size), (faces.ravel(),
                       np.repeat(np.arange(len(MENU)), faces.shape[1]))),
                      shape=(len(lookup), len(MENU)))


def contrast_variances(values):
    """Batched analytic variance for arbitrary item-menu payoffs.

    Used on differences where the same schedule serves both policies on each
    item. The orthogonal residual formula avoids cancellation near zero.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(MENU) or not np.isfinite(x).all():
        raise ValueError("expected finite item by quartet values")
    v = np.ascontiguousarray((x - x.mean(axis=1, keepdims=True)).T)
    w1, w2, w3 = (_incidence(d) for d in (1, 2, 3))
    nodes = (w1 @ v) / 78
    i, j = np.triu_indices(16, 1)
    coef = (w2 @ v - 12 * (nodes[i] + nodes[j])) / 66
    v -= w2.T @ coef
    triples = w3 @ v
    return (154 * np.einsum("ij,ij->j", v, v) +
            8 * np.einsum("ij,ij->j", triples, triples)) / (3300 * len(MENU))


def _payoff_batch(y, scores):
    """Stable historical tie priority is the increasing index of each menu."""
    if scores is None:  # H, the highest-priority system present
        return y[:, MENU[:, 0]], exposure.item_variances(y)
    order = np.argsort(-scores, kind="stable", axis=1)
    ranked = np.take_along_axis(y, order, axis=1)
    rank = np.argsort(order, axis=1).astype(np.uint8)
    best = rank[:, MENU[:, 0]]
    for col in MENU.T[1:]:
        np.minimum(best, rank[:, col], out=best)
    return np.take_along_axis(ranked, best, axis=1), exposure.item_variances(ranked)


@dataclass
class Period:
    # All payoffs/influences are points. Variances are squared points.
    menus: np.ndarray             # metric x 1820, weighted panel means
    n: int
    groups: np.ndarray            # sorted, kept in memory for alignment only
    influence: np.ndarray         # metric x linked group
    independent_var: np.ndarray   # metric, independent redraw per item
    mean_item_var: np.ndarray     # metric, random item's layout variance


def period(y, scores, groups, w, selected, batch_size=192):
    """Fixed historical order on both horizons. No refitting or resampling."""
    y = np.asarray(y, dtype=float)
    scores = np.asarray(scores, dtype=float)
    ids, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    n, t = y.shape
    w = np.asarray(w, dtype=float)
    if (t != 16 or scores.shape[:2] != (n, t) or scores.ndim != 3 or
            w.shape != (n,) or len(ids) < 2 or len(inverse) != n or batch_size < 1 or
            not np.isfinite(scores).all() or not np.isfinite(y).all() or
            np.min(y) < 0 or np.max(y) > 1 or
            not np.allclose(w, 1 / (counts[inverse] * len(ids)), rtol=1.e-12, atol=1.e-15)):
        raise ValueError("require finite historical-order table and equal mass per linked group")
    p, ja, jb = map(int, selected)
    if not all(0 <= j < scores.shape[2] for j in (p, ja, jb)):
        raise ValueError("judge index outside frozen roster")
    m = len(NAMES)
    menus = np.zeros((m, len(MENU)))
    item_value = np.empty((m, n))
    item_var = np.empty_like(item_value)
    for first in range(0, n, batch_size):
        sl = slice(first, first + batch_size)
        unique = {j: _payoff_batch(y[sl], None if j is None else scores[sl, :, j])
                  for j in dict.fromkeys([p, None, ja, jb])}
        for j, (u, v) in enumerate([(p, None), (None, None), (p, None),
                                    (ja, None), (jb, None), (ja, jb)]):
            z, var = unique[u]
            if NAMES[j] in CONTRASTS:
                z = z - unique[v][0]
                var = contrast_variances(z) if u != v else np.zeros(len(z))
            menus[j] += w[sl] @ z
            item_value[j, sl] = z.mean(axis=1)
            item_var[j, sl] = var
    menus *= SCALE
    item_value *= SCALE
    item_var *= SCALE**2
    # Exact normalized group influence used by mt_inference.View.reduce.
    mass = np.bincount(inverse, weights=w)
    center = menus.mean(axis=1)
    linked = np.stack([np.bincount(inverse, weights=row*w) for row in item_value])
    influence = (linked - center[:, None] * mass) * sqrt(len(ids) / (len(ids) - 1))
    assert np.allclose(center, item_value @ w, atol=1.e-9, rtol=0)
    assert np.allclose(influence.sum(1), 0., atol=1.e-9, rtol=0)
    assert np.allclose(menus[0] - menus[1], menus[2], atol=1.e-10)
    assert np.allclose(menus[3] - menus[4], menus[5], atol=1.e-10)
    return Period(menus, n, ids, influence, item_var @ (w*w), item_var @ w)


@lru_cache(None)
def random_schedules(seed):
    """Replay the 512 shared random permutations from round_fit.optimize."""
    rng = np.random.default_rng(int(seed) + 1)
    return np.stack([rounds.indices(rounds.rounds(4, rng.permutation(16))).ravel()
                     for _ in range(512)])


def _row_stats(period_data, j, random):
    f = period_data.menus[j]
    values = f[random].mean(axis=1)
    variance = exposure.layout_variance(f)
    assert variance <= period_data.mean_item_var[j] + 1.e-8
    return dict(mean=float(f.mean()), layout_sd=sqrt(variance),
                independent_item_sd=sqrt(period_data.independent_var[j]),
                rms_item_layout_sd=sqrt(period_data.mean_item_var[j]),
                prompt_se=float(np.linalg.norm(period_data.influence[j])),
                mc_mean=float(values.mean()), mc_sd=float(values.std(ddof=1)))


def _transfer(cov, sd_a, sd_b, name):
    # Correlation or slope is undefined if the requisite variance is zero.
    corr = None
    if sd_a > ZERO_SD and sd_b > ZERO_SD:
        corr = float(cov / (sd_a * sd_b))
        assert abs(corr) <= 1. + 1.e-8
        corr = min(1., max(-1., corr))
    beta = float(cov / sd_a**2) if sd_a > ZERO_SD else None
    bound = SCALE * (0.5 if name in CONTRASTS else 0.25)
    return dict(covariance=float(cov), correlation=corr, slope=beta,
                two_layout_bound=bound, two_layout_gain=float(cov / bound),
                two_layout_gain_full_range=float(cov / (4 * bound)))


def report(history, assessment, random):
    out = {}
    for j, name in enumerate(NAMES):
        h, b = history.menus[j], assessment.menus[j]
        a = _row_stats(history, j, random)
        z = _row_stats(assessment, j, random)
        cov = exposure.layout_covariance(h, b)
        trans = _transfer(cov, a["layout_sd"], z["layout_sd"], name)
        # A check on the exact randomized two-layout formula. This is separate
        # from deterministic extreme search and from the original 512-run SD.
        fa = h[random].mean(1).reshape(-1, 2)
        fb = b[random].mean(1).reshape(-1, 2)
        df, dg = fa[:, 0] - fa[:, 1], fb[:, 0] - fb[:, 1]
        assert abs(df).max() <= trans["two_layout_bound"] + 1.e-8
        trans["mc_soft_gain"] = float((df * dg).mean() / (2 * trans["two_layout_bound"]))
        trans["mc_best_of_two_gain"] = float((np.where(abs(df) > 1.e-10,
                                                       np.sign(df), 0.) * dg).mean() / 2)
        out[name] = dict(history=a, assessment=z, transfer=trans)
    return out


def _merge_periods(data, weights):
    # One permutation shared in historical-position coordinates across panels.
    # Component identifiers are used only to align the centered influences.
    names = list(weights)
    groups = np.unique(np.concatenate([data[p].groups for p in names]))
    rows = np.zeros((len(NAMES), len(groups)))
    for p, alpha in weights.items():
        places = np.searchsorted(groups, data[p].groups)
        rows[:, places] += alpha * data[p].influence
    return Period(sum(a * data[p].menus for p, a in weights.items()),
                  sum(data[p].n for p in names), groups, rows,
                  sum(a*a * data[p].independent_var for p, a in weights.items()),
                  sum(a * data[p].mean_item_var for p, a in weights.items()))


def aggregate(parts, raw_weights, random, metrics=None):
    """Panel-typical SDs and SDs of aggregate means under separate mechanisms."""
    if not raw_weights or not all(np.isfinite(v) and v > 0 for v in raw_weights.values()):
        raise ValueError("need positive panel weights")
    total = sum(raw_weights.values())
    weights = {p: float(v / total) for p, v in raw_weights.items()}
    if metrics is None:
        metrics = {p: report(*parts[p], random) for p in weights}
    merged = [_merge_periods({p: parts[p][index] for p in weights}, weights)
              for index in range(2)]
    combined = report(*merged, random)
    summary = {}
    for name in NAMES:
        rows = {p: metrics[p][name] for p in weights}
        within = {}
        independent = {}
        for side in PERIODS:
            fields = ("layout_sd", "independent_item_sd", "prompt_se", "mc_sd")
            within[side] = dict(
                mean_sd={f: sum(a * rows[p][side][f] for p, a in weights.items()) for f in fields},
                rms_sd={f: sqrt(sum(a * rows[p][side][f]**2 for p, a in weights.items()))
                        for f in fields})
            independent[side] = dict(layout_sd=sqrt(sum(
                (a * rows[p][side]["layout_sd"])**2 for p, a in weights.items())))
        # One independent permutation per panel, held fixed over its two periods.
        cov = sum(a*a * rows[p]["transfer"]["covariance"] for p, a in weights.items())
        independent["transfer"] = _transfer(cov, independent["history"]["layout_sd"],
                                             independent["assessment"]["layout_sd"], name)
        within["transfer"] = dict(
            mean_panel_gain=sum(a * rows[p]["transfer"]["two_layout_gain"]
                                for p, a in weights.items()),
            mean_panel_covariance=sum(a * rows[p]["transfer"]["covariance"]
                                      for p, a in weights.items()))
        summary[name] = dict(within_panels=within, mean_common_layout=combined[name],
                             mean_independent_layouts=independent)
    counts = {side: dict(items=p.n, linked_components=len(p.groups))
              for side, p in zip(PERIODS, merged)}
    return dict(weights=weights, counts=counts, metrics=summary)


def panel(a, b, record, fit, random):
    """Verify promoted actions, ordered menus, both matched winners and MC units."""
    h = record["history"]
    seq = np.asarray(h["sequence"], dtype=int)
    assert np.array_equal(seq, fit.order(a)[:16]) and len(seq) == 16
    assert (a.systems, a.judges, a.name) == (b.systems, b.judges, b.name)
    assert set(a.groups).isdisjoint(b.groups)
    if "judges" in record:
        assert record["judges"] == a.judges
    ja, jb = h["match"]["judges"]
    p = h["field"]["P"]
    names = h["match"]["names"]
    assert [ja, jb] == [h["select"][key] for key in names]
    selected = (p, ja, jb)
    designs = {k: np.asarray(v, dtype=int) for k, v in h["schedule"].items()}
    assert np.array_equal(rounds.menus(4), MENU)
    assert all(fit.certify(MENU, ids) for ids in designs.values())
    assert fit.token(random) == h["random_hash"]
    assert fit.fixed(b.scores[:, seq], h, designs, seq) == record["actions"]
    history, assessment = parts = tuple(
        period(t.y[:, seq], t.scores[:, seq], t.groups, t.w, selected) for t in (a, b))
    metrics = report(history, assessment, random)
    for key, ids in designs.items():
        _check(history.menus[[0, 3, 4]][:, ids].mean(1),
               SCALE * np.asarray(h["history"][key])[list(selected)])
    stats = record["statistics"]
    _check(metrics["P"]["assessment"]["mean"], stats["uniform"]["estimate"])
    _check(metrics["H"]["assessment"]["mean"], stats["uniform_H"]["estimate"])
    for key, which, sign in zip(names, ["a", "b"], [1, -1]):
        avg = assessment.menus[:, designs[key]].mean(1)
        _check(avg[[0, 3, 4]], np.asarray(record["details"][which]["payoffs"])[list(selected)])
        _check(sign * avg[5], stats["loss_" + which]["estimate"])

    # Only assessment P has an SD saved by the original random control.
    orig = record["details"]["random"]
    mc = metrics["P"]["assessment"]
    observed = assessment.menus[0, random].mean(1)
    assert orig["n"] == len(random)
    _check(mc["mc_sd"], orig["sd"])
    _check(mc["mc_mean"], orig["mean"])
    _check(abs(observed[::2] - observed[1::2]).mean(), orig["mean_abs"])
    comparison = dict(promoted_n=orig["n"], promoted_sd=orig["sd"],
                      replay_minus_promoted_sd=mc["mc_sd"] - orig["sd"],
                      analytic_minus_promoted_sd=mc["layout_sd"] - orig["sd"])
    counts = {side: dict(items=t.n, linked_components=len(t.groups))
              for side, t in zip(PERIODS, parts)}
    details = dict(task=a.task, counts=counts, judges={role: a.judges[j] for role, j in
                   zip(("P", "J_a", "J_b"), selected)}, matched_layouts=names,
                   metrics=metrics, comparison=comparison)
    return parts, details


def _summary(parts, weights, random, records):
    metrics = {k: v["metrics"] for k, v in records.items()}
    out = aggregate(parts, weights, random, metrics)
    comparisons = {k: records[k]["comparison"] for k in weights}
    diff = {k: v["analytic_minus_promoted_sd"] for k, v in comparisons.items()}
    out["comparison"] = dict(
        mean_promoted_sd=sum(a * comparisons[k]["promoted_sd"] for k, a in out["weights"].items()),
        mean_analytic_minus_promoted_sd=sum(a * diff[k] for k, a in out["weights"].items()),
        rms_analytic_minus_promoted_sd=sqrt(sum(a * diff[k]**2 for k, a in out["weights"].items())),
        max_abs_replay_minus_promoted_sd=max(abs(v["replay_minus_promoted_sd"])
                                             for v in comparisons.values()))
    return out


DEFINITIONS = dict(
    utility="100 times prescribed grade in [0,1], averaged over the 20 quartets of one schedule",
    units="points for means, SDs, SEs and gains, squared points for covariance, dimensionless slope and correlation",
    horizons="history and assessment on their own linked groups, equal group mass and equal items within group",
    menus="16 historical positions per panel, same 20 affine lines with uniform permutation of positions",
    fixed="system order, score ties by that order, selected judges and observed item outcomes all fixed",
    P="historical pair agreement judge", H="highest historical position available",
    J_a="judge selected on first historical matched layout",
    J_b="judge selected on second historical matched layout",
    contrasts="both policies use the same layout, ordered as P-H and J_a-J_b",
    mean="uniform mean over the 1820 quartets, also the population random layout mean",
    layout_sd="population SD of the panel mean over one common random permutation for all items",
    independent_item_sd="population SD of the panel mean with a fresh layout for every item, even within a linked group",
    rms_item_layout_sd="square root of item-weighted average individual layout variance",
    prompt_se="L2 norm of centered linked-group influences at uniform menu mean, conditional on frozen policies",
    transfer="same permutation used on both horizons. Slope is covariance / history variance",
    two_layout_gain="choose first of two iid layouts with probability 1/2 + (history1-history2)/(2*bound), expected assessment gain over random",
    two_layout_gain_full_range="same rule with bound multiplied by four, the full payoff range",
    mc="sample SD (ddof 1) and mean over original 512 permutations. Only assessment P had a saved SD",
    mc_soft_gain="mean conditional expected two-layout gain in 256 disjoint random pairs",
    mc_best_of_two_gain="choose larger history value in each pair, split ties within 1e-10 point, compare to pair mean",
    within_panels="weighted mean and root mean square of panel SDs or SEs, and weighted mean of panel transfers",
    mean_common_layout="weighted mean utility across panels sharing one permutation of historical positions across panels and horizons",
    mean_independent_layouts="weighted mean utility with iid permutations across panels, each fixed across horizons",
    aggregate_prompt_se="add weighted group influences before taking norm, aligning repeated group IDs across panels",
    comparison="original sample SD versus analytic population SD and replay SD for assessment P only",
    conditioning="descriptive split-specific variation, no refits or uncertainty allowance for history-based selection",
    zero_sd_threshold=ZERO_SD, promoted_replay_tolerance=TOLERANCE)


def _cases(mode, fit):
    if mode == "primary":
        from rank2.identity_data import read, SOURCES
        for source in SOURCES:
            yield from read(source, True).items()
    elif mode == "common":
        from rank2.expansion_check import read, validate, OUT
        assert validate() == read(OUT)
        z = read(fit.AUX)["panels"]
        cases, systems, _ = fit.read_tables(fit.aux_grades(), z)
        for key, (a, b) in cases.items():
            yield key, (fit.restrict(a, systems), fit.restrict(b, systems))
    else:
        raise ValueError("unknown case collection")


def run(mode):
    from rank2 import round_fit as fit
    from rank2.identity_assess import strata
    from rank2.identity_data import DIR, sha
    from rank2.identity_verify import proof
    from rank2.decision import save

    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    proof()
    source = DIR / {"primary": "round_primary.json", "common": "round_fit.json"}[mode]
    original = json.loads(source.read_text())
    panels = original["panels"]
    assert len(panels) == (30 if mode == "primary" else 9)
    seeds = {v["history"]["seed"] for v in panels.values()}
    assert seeds == {fit.ROUND_SEED}
    random = random_schedules(fit.ROUND_SEED)
    results, parts = {}, {}
    for name, (a, b) in _cases(mode, fit):
        assert name not in parts
        parts[name], results[name] = panel(a, b, panels[name], fit, random)
        print("verified", name, flush=True)
    assert parts.keys() == panels.keys()
    if mode == "primary":
        targets = strata(panels)
    else:
        targets = {group: dict.fromkeys(names, 1.) for group, names in [
            ("five", fit.PRIMARY), ("three", fit.CLEAN), ("development", ["livecodebench", "mmlupro"])]}
    assert targets.keys() == original["summary"].keys()
    summaries = {k: _summary(parts, w, random, results) for k, w in targets.items()}
    for name, summary in summaries.items():
        for policy, key in [("P", "uniform"), ("H", "uniform_H")]:
            row = summary["metrics"][policy]["mean_common_layout"]["assessment"]
            _check(row["mean"], original["summary"][name][key]["estimate"])
    files = [source, Path(__file__), Path(exposure.__file__), Path(fit.__file__), Path(rounds.__file__)]
    pins = {str(p.resolve().relative_to(ROOT)): sha(p) for p in files}
    out = dict(job=os.environ["SLURM_JOB_ID"], source_job=original["job"], mode=mode, pins=pins,
               permutation_seed=fit.ROUND_SEED + 1, permutations=len(random), definitions=DEFINITIONS,
               panels=results, summary=summaries)
    save(Path(os.environ["RANK_PRIVATE"]) / ("round_variance_" + mode + ".json"), out)
    print("PASS", mode, len(results), len(summaries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("primary", "common"))
    run(parser.parse_args().mode)
