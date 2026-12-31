"""Crossed choices and evaluation risk under historical schedule perturbations.

Use rank2/cpu.sh python3 -B -m rank2.round_risk primary (or common). Only run()
imports the authenticated data readers. Synthetic checks in test_round_risk.py.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from math import comb
import os
from pathlib import Path

import numpy as np
from rank2 import rounds
from rank2.mt_eval import choose

DRAWS = 2048
REUSABLE_SEED = 2026123193
ITEM_SEED = 2026123194
MENUS = rounds.menus(4)
LINES = rounds.rounds(4).reshape(20, 4)
RANK = np.array([comb(15 - r, 3) / comb(16, 4) for r in range(16)])
UTILITY_TOL = 1.e-10  # points, mirrors choose's tolerance for grades in [0,1]
PROMOTED_TOL = 1.e-5  # points, original payoff tables used float32
METHODS = ("uniform", "reusable", "per_item", "prompt")
COMPARISONS = (("matched", "crossed"), ("matched", "H"), ("matched", "P"),
               ("P", "H"), ("matched", "uniform"), ("matched", "historical_single"))


def check(actual, expected, tol=PROMOTED_TOL):
    if not np.allclose(actual, expected, atol=tol, rtol=0):
        raise ValueError(("replay mismatch", actual, expected))


def token(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<i4").tobytes()).hexdigest()


def panel_seed(name):
    return int.from_bytes(hashlib.sha256(f"{ITEM_SEED}/{name}".encode()).digest()[:8], "little")


@dataclass
class GroupData:
    groups: np.ndarray
    values: np.ndarray


def group_data(table, observations):
    """Each linked group weighs equally. Preserve unequal numbers of members."""
    groups, row, size = np.unique(table.groups, return_inverse=True, return_counts=True)
    row = row.ravel()
    assert len(groups) > 1 and len(row) == len(observations) and observations.ndim == 2
    check(table.w, 1. / (len(groups) * size[row]), 1.e-14)
    values = np.zeros((len(groups), observations.shape[1]))
    np.add.at(values, row, observations)
    values /= size[:, None]
    check(values.mean(0), table.w @ observations, 1.e-9)
    return GroupData(groups, values)


def linked(data, primary_ids, seed, draws, chunk=128):
    """Return [point, draws] for each panel with common component multipliers.

    Reproduce Shared/Extended in bounded memory. Consume the entire primary
    stream first, then use the same RNG on new components in sorted order.
    """
    primary = np.asarray(primary_ids)
    assert np.array_equal(primary, np.unique(primary))
    used = np.unique(np.concatenate([v.groups for v in data.values()]))
    extra = np.setdiff1d(used, primary)
    rng = np.random.default_rng(seed)
    result = {k: np.zeros((draws + 1, u.values.shape[1])) for k, u in data.items()}
    normal = {k: np.zeros(draws) for k in data}
    for ids in (primary, extra):
        if not len(ids):
            continue
        active = {}
        for k, u in data.items():
            _, ix, iy = np.intersect1d(ids, u.groups, return_indices=True)
            if len(ix):
                active[k] = ix, u.values[iy]
        for i in range(0, draws, chunk):
            stop = min(i + chunk, draws)
            exp = rng.exponential(size=(stop - i, len(ids)))
            for k, (ix, values) in active.items():
                w = exp[:, ix]
                normal[k][i:stop] += w.sum(1)
                result[k][i+1:stop+1] += w @ values
    for k, u in data.items():
        assert (normal[k] > 0).all()
        result[k][1:] /= normal[k][:, None]
        result[k][0] = u.values.mean(0)
    return result


def ranks(x):
    """Descending strict order including the frozen priority for tied scores."""
    return np.argsort(-np.asarray(x, dtype=float), kind="stable", axis=1)


def integrate(y, order):
    return np.einsum("r,irj->ij", RANK, np.take_along_axis(y[:, :, None], order, axis=1))


@lru_cache(None)
def _lookup():
    lut = np.full(1 << 16, -1, dtype=np.int16)
    bits = np.left_shift(1, np.arange(16)).astype(np.uint16)
    lut[np.bitwise_or.reduce(bits[MENUS], axis=-1)] = np.arange(len(MENUS))
    return lut, bits


def randomized(rng, shape):
    """Exact iid relabelings. A row permutes singleton bitmasks of the 16 names."""
    lut, bits = _lookup()
    labels = rng.permuted(np.broadcast_to(bits, (*shape, 16)), axis=-1)
    packed = labels[..., LINES[:, 0]]
    for col in LINES.T[1:]:
        packed |= labels[..., col]
    return lut[packed]


def item_menus(y, order):
    """Payoffs indexed by item, quartet and judge, sorted once per item."""
    rank = order.argsort(axis=1).astype(np.uint8)
    ranked = np.take_along_axis(y[:, :, None], order, axis=1)
    best = rank[:, MENUS[:, 0]]
    for col in MENUS.T[1:]:
        np.minimum(best, rank[:, col], out=best)
    return np.take_along_axis(ranked, best, axis=1)


def schedule_values(y, order, w, reusable, seed, batch=None):
    """One reusable random schedule per draw, versus one per item per draw.

    Only a batch of historical quartet tables is held in memory. Both policies
    use a common schedule across all judges on each item, never across draws.
    """
    y = np.asarray(y, dtype=float)
    n, t, judges = order.shape
    d = len(reusable)
    assert t == 16 and y.shape == (n, t) and reusable.shape == (d, 20)
    if batch is None:
        batch = max(1, min(64, 5_000_000 // (d * 20 * judges)))
    rng = np.random.default_rng(seed)
    shared = np.zeros((len(MENUS), judges))
    separate = np.zeros((d, judges))
    for start in range(0, n, batch):
        sl = slice(start, start + batch)
        bank = item_menus(y[sl], order[sl])
        bank *= w[sl, None, None]
        shared += bank.sum(0)
        ix = randomized(rng, (len(bank), d))
        # Keep draws contiguous, so summing over items and lines operates on
        # full draw-by-judge blocks. Collapse (item, menu) into one take.
        offsets = np.arange(len(bank)) * len(MENUS)
        flat = ix.transpose(2, 0, 1) + offsets[None, :, None]
        separate += np.take(bank.reshape(-1, judges), flat, axis=0).sum((0, 1)) / 20
    check(shared.mean(0), w @ integrate(y, order), 1.e-11)
    return shared[reusable].mean(1), separate, shared


def switch_columns(changed, delta, weights=None):
    """Expected switches and gross gains/losses per item in [0,1] units."""
    if weights is None:
        avg = lambda z: z.mean(1)
    else:
        avg = lambda z: np.einsum("ist,ist->i", weights, z)
    return dict(system=avg(changed), better=avg(delta > 0), worse=avg(delta < 0),
                gain=avg(np.maximum(delta, 0)), loss=avg(np.maximum(-delta, 0)))


def uniform_switches(y, order, exact):
    """Uniform-assessment switches from a rival to the exact historical choice.

    If s,t differ and judge A prefers s over t while B prefers t over s, they
    jointly win exactly C(d,2) quartets. Here d counts systems ranked below s
    by A and below t by B. No individual quartet needs to be sampled.
    """
    y = np.asarray(y, dtype=float)
    rank = order.argsort(axis=1)
    below = lambda j: (rank[:, :, None, j] < rank[:, None, :, j]).astype(np.int8)
    first = below(exact)
    delta = y[:, :, None] - y[:, None, :]
    rows = []
    for j in range(order.shape[2]):
        second = below(j).swapaxes(1, 2)
        d = (first @ second).astype(np.int16)
        p = (first * second) * d * (d - 1) / (2 * len(MENUS))
        same = np.diagonal(d, axis1=1, axis2=2)
        q = (same * (same-1) * (same-2)).sum(1) / (6 * len(MENUS))
        check(p.sum((1, 2)) + q, 1., 1.e-12)
        rows.append(switch_columns(p > 0, delta, p))
    result = {key: np.column_stack([z[key] for z in rows]) for key in rows[0]}
    v = integrate(y, order)
    check(result["gain"] - result["loss"], v[:, [exact]] - v, 1.e-12)
    return result


def action_bank(y, x, seq, ids):
    """Return frozen winners in historical coordinates plus original action hash."""
    g = MENUS[ids]
    selected = g[np.arange(20)[None, :, None], x[:, g, :].argmax(2)]
    actions = selected.transpose(2, 0, 1)
    prior = np.broadcast_to(g[:, 0], (len(y), 20))
    values = y[np.arange(len(y))[:, None], actions]
    return actions, prior, values, token(seq[actions])


def displacement(y, left, right):
    """Minimal switch frequencies across two schedules over all menu couplings.

    System and grade total variation are sharp separately. No arbitrary
    pairing of quartet positions across layouts is used.
    """
    i = np.arange(len(y))[:, None]
    grade_id = (y[:, :, None] == y[:, None, :]).argmax(2)
    def tv(a, b):
        diff = np.zeros_like(y)
        np.add.at(diff, (i, a), 1.)
        np.add.at(diff, (i, b), -1.)
        return abs(diff).sum(1) / 40
    return dict(system=tv(left, right), grade=tv(grade_id[i, left], grade_id[i, right]))


def matched_columns(y, x, seq, w, record):
    y = np.asarray(y, dtype=float)
    h = record["history"]
    names = h["match"]["names"]
    ja, jb = h["match"]["judges"]
    assert [ja, jb] == [h["select"][k] for k in names]
    assert [ja, jb] == [int(choose(np.asarray(h["history"][k]))) for k in names]
    historical = np.mean([h["history"][key] for key in names], axis=0)
    single = int(choose(historical))
    out, sides, raw, hashes = {}, [], [], {}
    for arm, key, j, other in zip(("a", "b"), names, (ja, jb), (jb, ja)):
        ids = np.asarray(h["schedule"][key], dtype=int)
        assert ids.shape == (20,) and np.min(ids) >= 0 and np.max(ids) < len(MENUS)
        assert rounds.validate(MENUS[ids].reshape(5, 4, 4))
        actions, prior, values, digest = action_bank(y, x, seq, ids)
        assert digest == record["actions"][key]
        hashes[arm] = digest
        by_judge = values.mean(2).T
        check(100 * w @ by_judge, record["details"][arm]["payoffs"])
        raw.append(by_judge)
        systems = dict(matched=actions[j], crossed=actions[other], H=prior,
                       P=actions[h["field"]["P"]], uniform=actions[h["uniform"]],
                       historical_single=actions[single])
        sides.append(systems)
        grades = {k: y[np.arange(len(y))[:, None], u] for k, u in systems.items()}
        for k, val in grades.items():
            out[f"{arm}/level/{k}"] = val.mean(1)
        for k, v in COMPARISONS:
            diff = grades[k] - grades[v]
            changed = systems[k] != systems[v]
            assert not np.any((diff != 0) & ~changed)
            for field, val in switch_columns(changed, diff).items():
                out[f"{arm}/{k}-{v}/{field}"] = val
            check(out[f"{arm}/{k}-{v}/gain"] - out[f"{arm}/{k}-{v}/loss"],
                  diff.mean(1), 1.e-12)
    for k in ("P", "H", "matched", "crossed"):
        for field, val in displacement(y, sides[0][k], sides[1][k]).items():
            out[f"tv/{k}/{field}"] = val
    avg = lambda key: (out["a/level/" + key] + out["b/level/" + key]) / 2
    fixed_gaps = avg("matched")[:, None] - np.mean(raw, axis=0)
    check(fixed_gaps[:, single], avg("matched") - avg("historical_single"), 1.e-12)
    check(np.mean(fixed_gaps[:, [ja, jb]], axis=1), (avg("matched") - avg("crossed"))/2, 1.e-12)
    return out, fixed_gaps, dict(action_hashes=hashes, historical_single=single,
                                  names=names, judged_by=[ja, jb])


def simulations(y, order, w, reusable, seed, prompt, b_y, b_order, b_w, record):
    d = len(reusable)
    exact_values = w @ integrate(y, order)
    exact = int(choose(exact_values))
    h = record["history"]
    old = h["uniform"]
    # Preserve the promoted comparator separately if its float32 tie differs.
    check(exact_values[old], exact_values[exact], PROMOTED_TOL/100)
    one, many, shared = schedule_values(y, order, w, reusable, seed)
    for name, ids in h["schedule"].items():
        check(100 * shared[ids].mean(0), 100 * np.asarray(h["history"][name]))
    check(prompt[0], exact_values, 1.e-11)
    scores = dict(uniform=np.broadcast_to(exact_values, one.shape), reusable=one,
                  per_item=many, prompt=prompt[1:])
    assert all(v.shape == one.shape for v in scores.values())
    assess_rows = integrate(b_y, b_order)
    assess = b_w @ assess_rows
    check(100 * assess[old], record["statistics"]["uniform_U"]["estimate"])
    switch = uniform_switches(b_y, b_order, exact)
    draws, frequencies, columns = {}, {}, {}
    for method, values in scores.items():
        winners = choose(values)
        freq = np.bincount(winners, minlength=len(assess)) / d
        frequencies[method] = freq.tolist()
        prefix = "risk/" + method + "/"
        columns[prefix + "utility"] = assess_rows @ freq
        for k, val in switch.items():
            columns[prefix + k] = val @ freq
        cost = assess[exact] - assess[winners]
        history_giveup = exact_values[exact] - exact_values[winners]
        assert np.min(history_giveup) >= -1.01e-12
        # Probabilities and grade differences all in 100-point units here.
        draws[method] = dict(
            changed=100. * (winners != exact),
            history_cost=100. * history_giveup,
            assessment_cost=100. * cost,
            assessment_cost_abs=100. * abs(cost),
            assessment_loses=100. * (cost > UTILITY_TOL / 100),
            assessment_wins=100. * (cost < -UTILITY_TOL / 100),
            assessment_oracle_regret=100. * (assess.max() - assess[winners]),
            assessment_utility=100. * assess[winners])
        check(100 * b_w @ (columns[prefix + "gain"] - columns[prefix + "loss"]),
              draws[method]["assessment_cost"].mean(), 1.e-9)
    meta = dict(exact=exact, promoted=old, disagreed=exact != old, frequencies=frequencies,
                historical_utility=(100*exact_values).tolist(),
                assessment_utility=(100*assess).tolist(), item_seed=seed)
    return columns, draws, meta


@dataclass
class Analysis:
    groups: GroupData
    keys: tuple
    trials: dict
    metadata: dict


def panel(a, b, record, prompt, reusable, seed):
    h = record["history"]
    seq = np.asarray(h["sequence"], dtype=int)
    assert seq.shape == (16,) and len(np.unique(seq)) == 16
    assert (a.systems, a.judges, a.name) == (b.systems, b.judges, b.name)
    assert np.min(seq) >= 0 and np.max(seq) < len(a.systems)
    assert set(a.groups).isdisjoint(b.groups)
    if "judges" in record:
        assert record["judges"] == a.judges
    ay, by = a.y[:, seq], b.y[:, seq]
    bx = b.scores[:, seq]
    columns, gaps, match = matched_columns(by, bx, seq, b.w, record)
    risk, trials, choice = simulations(ay, ranks(a.scores[:, seq]), a.w, reusable, seed, prompt,
                                       by, ranks(bx), b.w, record)
    columns.update(risk)
    meta = dict(task=a.task, judges=a.judges, match=match, choice=choice,
                history=dict(items=len(a.y), linked_components=len(set(a.groups))),
                assessment=dict(items=len(b.y), linked_components=len(set(b.groups))))
    values = np.column_stack([*columns.values(), gaps])
    return Analysis(group_data(b, 100 * values), tuple(columns), trials, meta)


def estimate(x):
    lo, hi = np.quantile(x[1:], [.025, .975])
    return dict(estimate=float(x[0]), ci=[float(lo), float(hi)])


def conditional(numerator, frequency):
    if frequency[0] == 0:
        return None
    assert np.min(frequency) > 0
    return estimate(100 * numerator / frequency)


def effects(values):
    """Positive direction is the first policy minus the second, both on one menu."""
    system, better, worse = [values[k] for k in ("system", "better", "worse")]
    gain, loss = values["gain"], values["loss"]
    grade = better + worse
    assert min((system-grade).min(), (better-gain).min(), (worse-loss).min()) > -1.e-8
    return dict(system_change=estimate(system), grade_change=estimate(grade),
                system_change_equal_grade=estimate(system-grade),
                better=estimate(better), worse=estimate(worse),
                gain=estimate(gain), loss=estimate(loss), net=estimate(gain-loss),
                absolute=estimate(gain+loss),
                mean_gain_if_better=conditional(gain, better),
                mean_loss_if_worse=conditional(loss, worse),
                net_if_system_changes=conditional(gain-loss, system),
                net_if_grade_changes=conditional(gain-loss, grade))


def matched_report(col):
    def arm(side):
        result = {}
        for target, base in COMPARISONS:
            pair = target + "-" + base
            z = {k: side(pair + "/" + k) for k in ("system", "better", "worse", "gain", "loss")}
            check(z["gain"] - z["loss"], side("level/" + target) - side("level/" + base), 1.e-8)
            result[pair] = effects(z)
        result["levels"] = {k: estimate(side("level/" + k))
                            for k in ("matched", "crossed", "P", "H", "uniform", "historical_single")}
        return result

    a = lambda key: col["a/" + key]
    b = lambda key: col["b/" + key]
    avg = lambda key: (a(key) + b(key))/2
    gap = lambda key: a(key) - b(key)
    layout = {}
    for policy in ("P", "H", "matched", "crossed"):
        layout[policy] = dict(utility_a_minus_b=estimate(gap("level/" + policy)),
                              system_tv=estimate(col[f"tv/{policy}/system"]),
                              grade_tv=estimate(col[f"tv/{policy}/grade"]))
    layout["P-H"] = dict(utility_a_minus_b=estimate(gap("level/P") - gap("level/H")))
    # The difference of system- and grade-switch frequencies relative to a
    # common matched policy. A/B labels retain their historical assignment.
    for field in ("system", "grade"):
        def count(base):
            k = "matched-" + base + "/"
            return avg(k+"system") if field == "system" else avg(k+"better") + avg(k+"worse")
        layout["matched_vs_H_minus_vs_P_" + field] = estimate(count("H") - count("P"))
    return dict(a=arm(a), b=arm(b), equal=arm(avg), across_schedules=layout)


def monte_carlo(x):
    """Distribution over historical perturbations, conditional on the split."""
    return dict(mean=float(np.mean(x)), sd=float(np.std(x, ddof=1)),
                mc_se=float(np.std(x, ddof=1)/np.sqrt(len(x))))


def typical(col, trials):
    result = {}
    for method, values in trials.items():
        prefix = "risk/" + method + "/"
        switch = effects({k: col[prefix + k] for k in ("system", "better", "worse", "gain", "loss")})
        cost = values["assessment_cost"]
        check(cost.mean(), switch["net"]["estimate"], 1.e-8)
        check(values["assessment_utility"].mean(), col[prefix + "utility"][0], 1.e-8)
        # At aggregation, this is the expected cost per changed panel-choice,
        # not the expectation of random ratios when several panels change.
        freq = values["changed"].mean()
        result[method] = dict(
            draws={k: monte_carlo(x) for k, x in values.items()},
            cost_quantiles=np.quantile(cost, [.05, .5, .95]).tolist(),
            conditional_cost_if_changed=float(100*cost.mean()/freq) if freq else None,
            conditional_abs_cost_if_changed=float(100*values["assessment_cost_abs"].mean()/freq)
                                            if freq else None,
            linked_assessment_utility=estimate(col[prefix + "utility"]),
            exact_minus_perturbed=switch)
    return result


def hindsight(gaps, judges, weights, net):
    """Matched minus best fixed raw judge with post-selection protection.

    For any assignment of one judge to each panel, its centered bootstrap
    contrast lies between sum alpha*min_j shift_pj and sum alpha*max_j
    shift_pj. These extrema are attained separately. The radius below covers
    every assignment simultaneously in the bootstrap law. Taking the minimum
    therefore avoids treating a hindsight-selected judge as precommitted.
    """
    gap, pair_gap, per_panel = 0., 0., {}
    lo = hi = 0.
    for k, alpha in weights.items():
        d = gaps[k]
        ja, jb = judges[k]
        center = d[0]
        shock = d[1:] - center
        lo = lo + alpha * shock.min(1)
        hi = hi + alpha * shock.max(1)
        gap += alpha * center.min()
        pair_gap += alpha * min(center[ja], center[jb])
        per_panel[k] = int(np.argmin(center))
    assert gap <= pair_gap + 1.e-8 and pair_gap <= net/2 + 1.e-8
    r = float(np.quantile(np.maximum(abs(lo), abs(hi)), .95, method="higher"))
    return dict(matched_minus_best_single=float(gap),
                matched_minus_best_of_two_single=float(pair_gap),
                half_matched_minus_crossed=float(net/2), best_single_indices=per_panel,
                simultaneous_radius=r, simultaneous_interval=[float(gap-r), float(gap+r)])


def summarize(results, replicates, raw):
    assert raw and min(raw.values()) > 0
    weights = {k: float(w / sum(raw.values())) for k, w in raw.items()}
    ref = results[next(iter(weights))]
    size = len(ref.keys)
    assert all(results[k].keys == ref.keys for k in weights)
    aggregate = sum(alpha * replicates[k][:, :size] for k, alpha in weights.items())
    col = dict(zip(ref.keys, aggregate.T))
    trials = {m: {f: sum(alpha * results[k].trials[m][f] for k, alpha in weights.items())
                  for f in ref.trials[m]} for m in METHODS}
    match = matched_report(col)
    gaps = {k: replicates[k][:, size:] for k in weights}
    judges = {k: results[k].metadata["match"]["judged_by"] for k in weights}
    net = match["equal"]["matched-crossed"]["net"]["estimate"]
    post = hindsight(gaps, judges, weights, net)
    changed = [k for k in weights if judges[k][0] != judges[k][1]]
    out = dict(weights=weights, count_different_judges=len(changed),
               weight_different_judges=sum(weights[k] for k in changed),
               matched=match, hindsight=post, risk=typical(col, trials))
    if len(weights) == 1:
        k = next(iter(weights))
        out["metadata"] = results[k].metadata
        out["matched_minus_fixed"] = {j: estimate(d) for j, d in
                                      zip(results[k].metadata["judges"], gaps[k].T)}
    return out


def verify_summary(result, source):
    """Replay promoted linked intervals on assessment with the same frozen choices."""
    m = result["matched"]
    checks = {"matched": m["equal"]["levels"]["matched"],
              "loss_a": m["a"]["matched-crossed"]["net"],
              "loss_b": m["b"]["matched-crossed"]["net"]}
    for role, suffix in [("crossed", "crossed"), ("P", "P"), ("H", "prior"), ("uniform", "uniform")]:
        checks["match-" + suffix] = m["equal"]["matched-" + role]["net"]
    for k, new in checks.items():
        for f in ("estimate", "ci"):
            check(new[f], source[k][f])


DEFINITIONS = dict(
    units="100 times grade in [0,1] and percentages for switches and probabilities. Judge frequency vectors and panel weights are fractions.",
    identity="Chosen system index. A different system may emit identical text. No string comparison.",
    menus="Top 16 and strict score priority frozen from history. P is the raw historical pair judge and H the highest priority in a menu.",
    horizons="Equal mass per linked component and equal members within each component, separately for historical and assessment items.",
    matched="Layout a or b, then uniform one of its 20 quartets. Apply both policies to the identical quartet and assessment item.",
    equal="A and B each with probability one half. Matched uses that layout's historical winner, crossed uses the other winner.",
    uniform="For matched comparisons only, use the original promoted uniform winner. For risk, choose on full precision rank integration.",
    historical_single="Raw judge maximizing historical average utility across the two matched schedules.",
    switches="First minus second on a common item and quartet. Exact grade inequality. Gross gain/loss are nonnegative unconditional amounts. Conditional magnitudes pool the respective events.",
    across_schedules="A minus B on expected utility. TV gives minimum switch frequency under an arbitrary coupling of the two uniform menu laws per item, sharp separately for systems and grades.",
    hindsight="One raw judge per panel on both layouts, optimized from assessment. Estimate only for selected identity. Simultaneous bootstrap interval protects all fixed judge assignments within that summary.",
    hindsight_bound="Matched minus best single <= matched minus better of its two single judges <= half matched minus crossed. Only the last expression is one precommitted contrast.",
    intervals="Conditional 95% paired percentile intervals over linked assessment components with fixed actions, except the simultaneous centered envelope for hindsight. No multiplicity adjustment across summaries.",
    risk="Perturb historical judge choice only. All assessment utilities integrate uniform quartets using the exact frozen rank weights. Cost = utility of exact historical winner minus selected. Negative cost is possible.",
    reusable="One fresh affine relabeling per draw, reused on every history item and across panels on historical positions.",
    per_item="Independent affine relabeling per history item per draw, even within a linked group. Same relabeling across all judges on the item.",
    prompt="Historical linked-component exponential bootstrap with fixed top 16, priority and uniform quartets. No order or priority refitting.",
    draws="Within each simulation draw, take prescribed weighted average across panels. MC SE measures randomization error conditional on these data. Cost quantiles are 5%, 50%, 95% of draw means.",
    assessment_loses="Percentage of panel choices with strictly lower uniform assessment utility than exact, within 1e-10 point tolerance. Wins reverse the sign.",
    assessment_oracle_regret="Descriptive cost relative to the empirical best raw judge on uniform assessment quartets, with no selected-judge interval.",
    exact_minus_perturbed="Assessment changes from simulated winner to exact historical uniform winner on a common quartet. Linked intervals hold the empirical simulation mixture fixed.",
    randomization="Independent streams per mechanism, exponential per linked component shared across panels and normalized within panel. Primary stream followed by new component IDs in sorted order.",
    panel_seed="Little-endian integer from first eight SHA256 bytes of the string item_seed/panel_key",
    caveats="Development data. Frozen policies and conditional diagnostic intervals. No uncertainty for selecting the matched layouts or top 16, no guarantee that schedule perturbations improve assessment.")


def run(mode):
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    from rank2 import round_fit as fit, round_variance as variance
    from rank2.identity_data import DIR, ROOT, sha
    from rank2.identity_assess import strata
    from rank2.identity_verify import proof, REFIT_SEED, SEED, DRAWS as ASSESSMENT_DRAWS
    from rank2.decision import save

    verified = proof()
    origin = ROOT / ".bench/rank2" / verified["job"] / "components.json"
    assert sha(origin) == verified["groups"]
    history_ids, assessment_ids = json.loads(origin.read_text())
    source = DIR / {"primary": "round_primary.json", "common": "round_fit.json"}[mode]
    original = json.loads(source.read_text())
    assert (original["seed"], original["draws"]) == (SEED, ASSESSMENT_DRAWS)
    panels = original["panels"]
    cases = dict(variance._cases(mode, fit))
    assert cases.keys() == panels.keys() and len(cases) == (30 if mode == "primary" else 9)
    history = {}
    for k, (a, b) in cases.items():
        seq = np.asarray(panels[k]["history"]["sequence"], dtype=int)
        assert np.array_equal(seq, fit.order(a)[:16])
        y = a.y[:, seq]
        history[k] = group_data(a, integrate(y, ranks(a.scores[:, seq])))
    prompt = linked(history, history_ids, REFIT_SEED, DRAWS)
    reusable = randomized(np.random.default_rng(REUSABLE_SEED), (DRAWS,))
    results = {}
    for k in list(cases):
        a, b = cases.pop(k)
        results[k] = panel(a, b, panels[k], prompt.pop(k), reusable, panel_seed(k))
        print("verified", k, flush=True)
    replicates = linked({k: z.groups for k, z in results.items()}, assessment_ids, SEED, ASSESSMENT_DRAWS)
    detail = {}
    for k in panels:
        detail[k] = summarize(results, replicates, {k: 1.})
        verify_summary(detail[k], panels[k]["statistics"])
    if mode == "primary":
        targets = strata(panels)
    else:
        targets = {g: dict.fromkeys(names, 1.) for g, names in [
            ("five", fit.PRIMARY), ("three", fit.CLEAN), ("development", ["livecodebench", "mmlupro"])]}
    assert targets.keys() == original["summary"].keys()
    summaries = {}
    for k, weights in targets.items():
        summaries[k] = summarize(results, replicates, weights)
        verify_summary(summaries[k], original["summary"][k])
    files = [source, Path(__file__), Path(fit.__file__), Path(variance.__file__), Path(rounds.__file__)]
    pins = {str(p.resolve().relative_to(ROOT)): sha(p) for p in files}
    out = dict(job=os.environ["SLURM_JOB_ID"], source_job=original["job"], mode=mode, pins=pins,
               component_hash=verified["groups"], definitions=DEFINITIONS, draws=DRAWS,
               assessment_draws=ASSESSMENT_DRAWS, reusable_hash=token(reusable),
               seeds=dict(reusable=REUSABLE_SEED, item=ITEM_SEED, history=REFIT_SEED, assessment=SEED),
               panels=detail, summary=summaries)
    save(Path(os.environ["RANK_PRIVATE"]) / ("round_risk_" + mode + ".json"), out)
    print("PASS", mode, len(detail), len(summaries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("primary", "common"))
    run(parser.parse_args().mode)
