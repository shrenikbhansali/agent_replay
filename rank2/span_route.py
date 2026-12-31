"""Four logical verdicts for a fixed answer bank, without reading grades.

See menu_construction.md. labels are normalized ANSWER CLASS identifiers,
never correctness labels. Columns are in original reader order. Every
policy is an (n,10) float64 probability array on those readers. Uniform
randomized actions integrate all six ordered judge pairs or all three
single judges. Fixed strings use K=keep W, R=review, N=admit in PAIRS
order. The two letters after winner_ or majority_ specify the false,
true branches respectively, for W=A or an absolute majority for A.

events contains private arrays. eligible, majority and classes are (n,).
nominees is (n,3) for A,B,C, falling back to A when a class is absent.
first, loser, review, new and chosen are (n,6) original reader IDs in
PAIRS order. margin and admit are (n,6), respectively |score(A)-score(B)|
and the gate's decision to admit C. On ineligible rows, all five winner
and loser fields hold the common fallback, with margin=0 and admit=False.
No grade or outcome is used. Publish only the JSON cost and diagnostics
summaries or the returned ceiling certificates, never the rows.
"""
from __future__ import annotations

from collections import Counter
from itertools import permutations, product
from math import gcd, lcm

import numpy as np


TAGS = ("ms24", "o332", "q314")
ARMS = ("q", "e", "b")
PAIRS = tuple(permutations(TAGS, 2))
WIDTH = 10
CAP = 8192
FIXED = tuple("fixed_"+"".join(p) for p in product("KRN", repeat=len(PAIRS)))
CONDITIONED = tuple(f"{name}_{a}{b}" for name in ("winner", "majority")
                    for a, b in product("RN", repeat=2))
FOUR = ("vote4", "hist4", "raw4")
SCALE = 10**9


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _labels(labels):
    x = np.asarray(labels)
    _check(x.ndim == 2 and x.shape[1] == WIDTH and len(x) and x.dtype.kind in "iu"
           and x.min() >= 0 and x.max() < WIDTH, "expected ten within-row answer class IDs")
    return x.astype(np.intp, copy=False)


def _groups(groups, n):
    g = np.asarray(groups)
    _check(g.shape == (n,) and g.dtype.kind in "UiOu", "invalid groups")
    if g.dtype.kind == "O":
        _check(all(isinstance(s, str) and s for s in g), "expected group identifiers")
    return g


def _weights(groups, mask):
    """Return full-length weights averaging represented groups then their rows."""
    _, inverse, counts = np.unique(groups[mask], return_inverse=True, return_counts=True)
    _check(len(counts), "empty evaluation mask")
    w = np.zeros(len(mask))
    w[mask] = 1. / (len(counts)*counts[inverse])
    return w


def _median(x, groups):
    """Lower weighted median with an exact rational half-mass test."""
    counts = Counter(groups)
    denominator = lcm(*set(counts.values()))
    units = {k: denominator//c for k, c in counts.items()}
    total, running = denominator*len(units), 0
    for i in np.argsort(x, kind="stable"):
        running += units[groups[i]]
        if 2*running >= total:
            return float(x[i])
    raise ValueError("no eligible historical margins")


def _nominate(order, y):
    seq = np.asarray(order)
    _check(seq.dtype.kind in "iu" and np.array_equal(np.sort(seq), np.arange(WIDTH)),
           "order must permute the ten original reader IDs")
    seq = seq.astype(np.intp)
    priority = np.argsort(seq)
    # A representative is the highest priority reader in each class.
    r = np.arange(len(y))[:, None]
    count = np.zeros_like(y)
    best = np.full_like(y, WIDTH)
    np.add.at(count, (r, y), 1)
    np.minimum.at(best, (r, y), priority[None, :])
    nclasses = (count > 0).sum(axis=1)
    menus = {}
    for name, key in (("vote4", best-(WIDTH+1)*count), ("hist4", best)):
        cls = np.argsort(key, axis=1, kind="stable")[:, :4]
        pos = np.take_along_axis(best, cls, axis=1)
        # The missing columns use a placeholder, never charged or ranked.
        menus[name] = seq[np.where(pos == WIDTH, pos[:, :1], pos)]
    menus["raw4"] = np.broadcast_to(seq[:4], (len(y), 4))
    return priority, menus, nclasses, count.max(axis=1) > WIDTH//2


def _win(score, priority, a, b):
    i = np.arange(len(score))
    left, right = score[i, a], score[i, b]
    return np.where((left > right) | ((left == right) & (priority[a] < priority[b])), a, b)


def _probability(ids):
    """Uniform over the columns, accumulating multiple votes for the same reader."""
    ids = np.asarray(ids)
    if ids.ndim == 1:
        ids = ids[:, None]
    n, k = ids.shape
    flat = (np.arange(n)[:, None]*WIDTH + ids).ravel()
    return np.bincount(flat, minlength=n*WIDTH).reshape(n, WIDTH) / k


def _events(priority, menus, count, majority, scores, groups, history):
    n = len(count)
    eligible = count >= 3
    fit = history & eligible
    _check(fit.any() or not eligible.any(), "no eligible history for selecting the gate")
    ids = menus["vote4"][:, :3]
    a, b, c = ids.T
    i = np.arange(n)
    margins, medians, best = {}, {}, {}
    for tag in TAGS:
        x = scores[tag]
        best[tag] = _win(x, priority, a, b)
        gap = np.abs(x[i, a]-x[i, b])
        _check(np.isfinite(gap).all(), "nonfinite comparison margin")
        margins[tag] = np.where(eligible, gap, 0.)
        medians[tag] = _median(gap[fit], groups[fit]) if fit.any() else None
    route = dict(eligible=eligible, majority=majority, classes=count, nominees=ids)
    for name in ("first", "loser", "review", "new", "chosen"):
        route[name] = np.empty((n, len(PAIRS)), dtype=np.intp)
    route["margin"] = np.empty((n, len(PAIRS)))
    route["admit"] = np.zeros((n, len(PAIRS)), dtype=bool)
    for ix, (j, k) in enumerate(PAIRS):
        review = best[k]  # Comparing W,L is the same comparison as A,B.
        w = np.where(eligible, best[j], review)
        loser = np.where(eligible, np.where(w == a, b, a), review)
        new = np.where(eligible, _win(scores[k], priority, w, c), review)
        route["margin"][:, ix] = margins[j]
        if medians[j] is not None:
            route["admit"][:, ix] = eligible & (margins[j] > medians[j])
        route["first"][:, ix] = w
        route["loser"][:, ix] = loser
        route["review"][:, ix] = review
        route["new"][:, ix] = new
        route["chosen"][:, ix] = np.where(route["admit"][:, ix], new, review)
    return route, medians


def _conditions(events):
    flags = {"winner": events["first"] == events["nominees"][:, :1],
             "majority": events["majority"][:, None]}
    for name in CONDITIONED:
        key, branches = name.split("_")
        yield name, np.broadcast_to(np.where(flags[key], branches[1] == "N", branches[0] == "N"),
                                    events["admit"].shape) & events["eligible"][:, None]


def _policies(priority, menus, scores, ev):
    n = len(ev["classes"])
    out = {name: _probability(ev["nominees"][:, j]) for j, name in enumerate("ABC")}
    out["leader"] = _probability(menus["raw4"][:, 0])
    i = np.arange(n)[:, None]
    for name, ids in menus.items():
        take = np.arange(4) < ev["classes"][:, None] if name != "raw4" else np.ones_like(ids, bool)
        # Sort the short menu by historical priority before any score tie.
        rank = np.argsort(priority[ids], axis=1, kind="stable")
        ranked = np.take_along_axis(ids, rank, axis=1)
        allowed = np.take_along_axis(take, rank, axis=1)
        actions = []
        for tag in TAGS:
            values = np.where(allowed, scores[tag][i, ranked], -np.inf)
            pick = ranked[i[:, 0], values.argmax(axis=1)]
            out[f"{name}_{tag}"] = _probability(pick)
            actions.append(pick)
        out[name] = _probability(np.column_stack(actions))
    actions = {"K": ev["first"], "R": ev["review"], "N": ev["new"]}
    for name in FIXED:
        ids = np.column_stack([actions[k][:, j] for j, k in enumerate(name[6:])])
        out[name] = _probability(ids)
    for alias, key in (("keep", "K"), ("review", "R"), ("admit", "N")):
        out[alias] = out["fixed_"+key*len(PAIRS)]
    for name, admit in _conditions(ev):
        out[name] = _probability(np.where(admit, ev["new"], ev["review"]))
    out["gate"] = _probability(ev["chosen"])
    return out


def _cost(ev, menus, lengths, refs, weights):
    """Per-item means under the target weights. Distinct inputs are within item and model."""
    fields = ["calls", "raw_tokens", "prefill_tokens", "clipped_calls"]
    if refs is not None:
        fields += ["distinct_inputs", "distinct_prefill_tokens"]
    masks = list(weights)
    w = np.vstack(list(weights.values()))
    shape = (len(masks), len(TAGS), len(fields))
    i = np.arange(len(ev["classes"]))[:, None]

    def summary(tag, ids, query):
        query = np.broadcast_to(query, ids.shape)
        raw = lengths[tag][i, ids]
        clipped = np.minimum(raw, CAP)
        totals = [query.sum(1), (raw*query).sum(1), (clipped*query).sum(1),
                  ((raw > CAP) & query).sum(1)]
        if refs is not None:
            row = refs[tag][i, ids]
            unique = query.copy()
            for j in range(1, ids.shape[1]):
                unique[:, j] &= ~((row[:, :j] == row[:, j, None]) & query[:, :j]).any(1)
            totals.extend([unique.sum(1), (clipped*unique).sum(1)])
        out = np.zeros(shape)
        out[:, TAGS.index(tag), :] = np.einsum("gn,nv->gv", w, np.column_stack(totals))
        return out

    count, eligible = ev["classes"], ev["eligible"]
    pair_ids = ev["nominees"][:, :2]
    result = dict.fromkeys(["A", "B", "C", "leader"], np.zeros(shape))
    for name, ids in menus.items():
        take = np.ones_like(ids, bool) if name == "raw4" else (
            (np.arange(4) < count[:, None]) & (count[:, None] > 1))
        for tag in TAGS:
            result[name+"_"+tag] = summary(tag, ids, take)
        result[name] = sum(result[name+"_"+tag] for tag in TAGS)/len(TAGS)

    flags = dict(_conditions(ev))
    flags["gate"] = ev["admit"]
    for key in [*flags, "keep", "review", "admit"]:
        result[key] = np.zeros(shape)
    fixed = {}
    for p, (j, k) in enumerate(PAIRS):
        base = summary(j, pair_ids, eligible[:, None])
        left = np.where(eligible, ev["first"][:, p], pair_ids[:, 0])
        loser = ev["loser"][:, p]
        def second(admit, keep=False):
            right = np.where(eligible, np.where(admit, ev["nominees"][:, 2], loser), pair_ids[:, 1])
            ask = (count == 2) if keep else (count >= 2)
            return base + summary(k, np.column_stack((left, right)), ask[:, None])
        key = j+"_"+k
        fixed[key] = dict(K=second(False, keep=True), R=second(False), N=second(True))
        for name, action in (("keep", "K"), ("review", "R"), ("admit", "N")):
            result[name] += fixed[key][action]/len(PAIRS)
        for name, flag in flags.items():
            result[name] += second(flag[:, p])/len(PAIRS)

    def record(values):
        return dict(total=dict(zip(fields, values.sum(0).tolist())),
                    models={tag: dict(zip(fields, row.tolist())) for tag, row in zip(TAGS, values)})
    by_split = {}
    for p, name in enumerate(masks):
        by_split[name] = dict(policies={key: record(value[p]) for key, value in result.items()},
                             fixed_pairs={ij: {b: record(u[p]) for b, u in branches.items()}
                                          for ij, branches in fixed.items()})
    return by_split


def _summary(ev, medians, splits, weights):
    data = dict(medians=medians)
    for side, w in weights.items():
        keep = splits[side]
        g = ev["admit"]
        eligible = ev["eligible"][:, None]
        moved = ev["review"] != ev["new"]
        def rate(mask):
            return float(np.sum(w * np.mean(mask, axis=1)))
        pos = rate(g & moved)
        neg = rate(~g & moved)
        data[side] = dict(rows=int(keep.sum()), classes={str(k): int(n)
                          for k, n in sorted(Counter(ev["classes"][keep]).items())},
                          eligible=rate(eligible), gate_admit=rate(g),
                          gate_review=rate(~g & eligible), tied_first=rate((ev["margin"] == 0) & eligible),
                          different_outputs=rate(moved), differences_on_admit=pos,
                          differences_on_review=neg, two_policy_upper=min(pos, neg))
    return data


def routes(order, labels, scores, lengths, groups, history, *, refs=None):
    """Return policies, events, cost and diagnostics under each of q, e and b.

    Order is high priority first. scores, lengths and optional token references
    are tag -> arm -> (n,10). Fit each arm's medians on eligible historical rows
    only. Cost is mean per question, uniform groups then questions within group.
    For fixed_abc... average the corresponding six cost[split]['fixed_pairs']
    entries. Distinct input counts require refs and are local to each item.
    vote4/hist4 use up to four different normalized classes. raw4 scores all
    four historical reader slots even if some responses are equivalent.
    """
    y = _labels(labels)
    n = len(y)
    groups = _groups(groups, n)
    history = np.asarray(history)
    _check(history.shape == (n,) and history.dtype == bool, "history must be boolean")
    _check(not set(groups[history]) & set(groups[~history]), "group crosses splits")
    for bank in (scores, lengths) if refs is None else (scores, lengths, refs):
        _check(set(bank) == set(TAGS) and all(set(bank[t]) == set(ARMS) for t in TAGS),
               "judge or treatment roster changed")
    splits = dict(history=history, assess=~history)
    weights = {side: _weights(groups, mask) for side, mask in splits.items() if mask.any()}
    priority, menus, count, majority = _nominate(order, y)
    all_arms = {}
    for arm in ARMS:
        x, tokens = {}, {}
        cache = None if refs is None else {}
        for tag in TAGS:
            s = np.asarray(scores[tag][arm])
            l = np.asarray(lengths[tag][arm])
            _check(s.shape == l.shape == y.shape and s.dtype.kind in "iuf" and l.dtype.kind in "iuf",
                   "invalid bank shape or type")
            _check(np.isfinite(s).all() and np.isfinite(l).all() and np.all(l > 0)
                   and np.array_equal(l, np.rint(l)), "invalid score or token length")
            x[tag] = s.astype(float, copy=False)
            tokens[tag] = l.astype(float, copy=False)
            if refs is not None:
                r = np.asarray(refs[tag][arm])
                _check(r.shape == y.shape and r.dtype.kind in "iu" and np.all(r >= 0),
                       "invalid cached input IDs")
                ix = np.argsort(r.ravel(), kind="stable")
                same = np.diff(r.ravel()[ix]) == 0
                for v in (x[tag], np.minimum(tokens[tag], CAP)):
                    vv = v.ravel()[ix]
                    _check(np.array_equal(vv[1:][same], vv[:-1][same]), "inconsistent cached input")
                cache[tag] = r
        ev, medians = _events(priority, menus, count, majority, x, groups, history)
        all_arms[arm] = dict(policies=_policies(priority, menus, x, ev), events=ev,
                             cost=_cost(ev, menus, tokens, cache, weights),
                             diagnostics=_summary(ev, medians, splits, weights))
    return all_arms


def _quantize(values, total):
    x = np.maximum(np.asarray(values, dtype=float), 0.)
    if not total:
        return np.zeros(len(x), dtype=np.int64)
    _check(np.isfinite(x).all() and x.sum() > 0, "missing mixture mass")
    scaled = total*x/x.sum()
    out = np.floor(scaled).astype(np.int64)
    missing = int(total-out.sum())
    _check(0 <= missing <= len(x), "invalid rounded simplex")
    out[np.argsort(out-scaled, kind="stable")[:missing]] += 1
    return out


def _sparse_mixture(prices, extra):
    # Quantize a common branch-family weight and six conditional mixtures.
    # A shared uniform draw implements them with at most 13 fixed policies.
    first = _quantize([prices[0], *prices[13:]], SCALE)
    branch = int(first[0])
    mix = Counter({key: int(v) for key, v in zip(extra, first[1:]) if v})
    cuts = {0, branch}
    by_pair = []
    for p in range(6):
        r, n = prices[1+2*p:3+2*p]
        k, rr, _ = _quantize([prices[0]-r-n, r, n], branch)
        by_pair.append((int(k), int(k+rr)))
        cuts.update(by_pair[-1])
    points = sorted(cuts)
    for lo, hi in zip(points, points[1:]):
        actions = "".join("K" if lo < left else "R" if lo < right else "N"
                          for left, right in by_pair)
        mix["fixed_"+actions] += hi-lo
    _check(sum(mix.values()) == SCALE and all(v > 0 for v in mix.values()), "invalid witness")
    return dict(sorted(mix.items()))


def _optimize(columns, weights, extra):
    """Dual of the minimum-TV problem, in units of sixths of an answer.

    For any vector h bounded by the question weights, the cheapest fixed
    six-way policy costs z[0] + sum_p min(0, z[p,R], z[p,N]) where z=F.T@h.
    Maximize its lower envelope with all other rivals. The LP has one row
    per column of F. Constraint prices yield a feasible rival mixture after
    projection and rounding. Its actual TV is evaluated independently.
    """
    from scipy.optimize import linprog

    F = np.stack(columns, axis=1)
    use = (F != 0).any(axis=1)
    if not use.any():
        return {"fixed_KKKKKK": SCALE}, 0.
    # Identical linear forms share one absolute value in the primal.
    compact = np.ascontiguousarray(F[use])
    key = compact.view(np.dtype((np.void, compact.shape[1]))).ravel()
    _, ix, dest = np.unique(key, return_index=True, return_inverse=True)
    compact = compact[ix]
    summed = np.bincount(dest.ravel(), weights=np.repeat(weights, WIDTH)[use])
    scale = float(len(weights))
    size, constraints = compact.shape
    A = np.zeros((constraints, size+7))
    A[:, :size] = -compact.T
    A[0, size:size+6] = -1
    A[0, -1] = A[13:, -1] = 1.
    A[np.arange(1, 13), size+np.arange(12)//2] = 1.
    bounds = np.zeros((size+7, 2))
    bounds[:size, 0] = -scale*summed
    bounds[:size, 1] = scale*summed
    bounds[size:, 0] = -np.inf
    bounds[-1, 1] = np.inf
    objective = np.zeros(size+7)
    objective[-1] = -1.
    lp = linprog(objective, A_ub=A, b_ub=np.zeros(constraints), bounds=bounds,
                 method="highs-ds", options={"primal_feasibility_tolerance": 1.e-9,
                                             "dual_feasibility_tolerance": 1.e-9})
    _check(lp.success and np.isfinite(lp.fun), "score-only LP failed")
    return _sparse_mixture(-lp.ineqlin.marginals, extra), -float(lp.fun)/(12*scale)


def _counts(policies, labels, mask):
    """Collapse reader probabilities onto normalized classes in exact sixths."""
    n = len(labels)
    slot = (np.arange(n)[:, None]*WIDTH + labels).ravel()
    def get(name):
        arr = np.asarray(policies[name])
        _check(arr.shape == (len(mask), WIDTH), "invalid policy shape")
        scaled = arr[mask]*6.
        counts = np.rint(scaled)
        _check(np.all((counts >= 0) & (counts <= 6)) and np.all(counts.sum(1) == 6)
               and np.max(np.abs(scaled-counts)) <= 1.e-6,
               "policies must be probabilities in sixths")
        values = np.bincount(slot, weights=counts.ravel(), minlength=n*WIDTH)
        return values.astype(np.int8)
    return get


def _fraction(get, groups, mixture):
    """Recompute exact TV from actual integer mixture and normalized actions."""
    _check(sum(mixture.values()) == SCALE and all(type(s) is int and s > 0 for s in mixture.values()),
           "invalid mixture weights")
    diff = get("gate").astype(np.int64)*SCALE
    for name, u in mixture.items():
        _check(name != "gate", "gate cannot be its own control")
        diff -= u*get(name).astype(np.int64)
    by_item = np.abs(diff).reshape(-1, WIDTH).sum(axis=1)
    group_sums, counts = Counter(), Counter(groups)
    for name, value in zip(groups, by_item):
        group_sums[name] += int(value)
    unit = lcm(*set(counts.values()))
    numerator = sum(group_sums[k]*(unit//n) for k, n in counts.items())
    denominator = unit*len(counts)*12*SCALE
    _check(0 <= numerator <= denominator, "invalid total variation")
    factor = gcd(numerator, denominator)
    return [numerator//factor, denominator//factor]


def _selected(policies, labels, mask, groups):
    y = _labels(labels)
    g = _groups(groups, len(y))
    use = np.asarray(mask)
    _check(use.shape == (len(y),) and use.dtype == bool and use.any(), "need a nonempty boolean mask")
    return _counts(policies, y[use], use), g[use]


def verify_ceiling(policies, labels, mask, groups, result):
    """Independently replay the sparse upper witnesses without SciPy."""
    get, selected = _selected(policies, labels, mask, groups)
    _check(set(result) == {"branch", "all"}, "missing comparator class")
    for key, item in result.items():
        _check(item["scale"] == SCALE, "wrong quantization scale")
        if key == "branch":
            _check(set(item["mixture"]) <= set(FIXED), "invalid branch witness")
        a, b = _fraction(get, selected, item["mixture"])
        _check([a, b] == item["fraction"] and a/b == item["upper"], "TV mismatch")
    return True


def ceiling(policies, labels, mask, groups):
    """Ceiling on the gate's advantage over the strongest *fixed policy*.

    Input policies is one arm of routes(...)[arm]['policies']. The branch set
    contains all 729 K/R/N assignments. All adds the other named controls.
    Weights are uniform on represented groups and then on the selected rows
    inside each group. After merging grade-equivalent answer classes, a
    mixture's weighted TV to the gate bounds its possible utility advantage
    for every [0,1] answer grade table. A best fixed rival is at least as good
    as this mixture. See menu_construction.md for sharpness with real means.

    The reported upper is the exact rational TV (fraction) rounded to float.
    lp is a numerical optimization diagnostic. The feasible upper claim is
    checked using only the exported mixture and the caller's grade-free inputs.
    No solver, grade observations or individual IDs enter the verification result.
    """
    get, selected = _selected(policies, labels, mask, groups)
    _check(set(FIXED) <= policies.keys(), "fixed policies missing")
    weights = _weights(selected, np.ones(len(selected), bool))
    target = get("gate")
    base = get("fixed_KKKKKK")
    columns = [base-target]
    for ix in range(6):
        for choice in "RN":
            name = "fixed_" + "K"*ix + choice + "K"*(5-ix)
            columns.append(get(name)-base)
    extra = sorted(set(policies).difference(FIXED, {"gate", "review", "admit", "keep"}))
    result = {}
    for kind, others in (("branch", []), ("all", extra)):
        mix, opt = _optimize(columns+[get(name)-target for name in others], weights, others)
        fraction = _fraction(get, selected, mix)
        if kind == "all":
            # The rounded larger simplex can lose a fraction of a grid step.
            # The smaller family's sparse certificate is also feasible here.
            a, b = result["branch"]["fraction"]
            if a*fraction[1] < fraction[0]*b:
                mix, fraction = dict(result["branch"]["mixture"]), [a, b]
        upper = fraction[0]/fraction[1]
        _check(abs(upper-opt) < 1.e-6, "optimized TV failed independent witness check")
        result[kind] = dict(upper=upper, fraction=fraction, lp=opt,
                            scale=SCALE, mixture=mix)
    return result
