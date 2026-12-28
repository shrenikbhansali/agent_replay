"""Exact 3x3 opponent matching with fixed per-record difficulty and domain quotas.

All objectives have the same test for the two evaluated systems. Units in the
optimization are twice the number of correct comparisons, so half-credit and
strict evaluation have identical integer arithmetic.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
from math import lcm, sqrt
import heapq

import numpy as np


DOMAINS = ("chat", "math", "code", "safety")
SWAPS = np.array([[1, 0, 2], [2, 1, 0], [0, 2, 1]], dtype=int)
DRAWS = 100000
SEED = 148291


def swaps():
    """One hard, one normal, one easy excludes identity and both 3-cycles."""
    good = [p for p in permutations(range(3)) if
            sorted(int(np.sign(j - i)) for i, j in enumerate(p)) == [-1, 0, 1]]
    assert sorted(good) == sorted(map(tuple, SWAPS))
    assert (np.sort(SWAPS, axis=0) == np.arange(3)[:, None]).all()
    return SWAPS


def triple(m):
    """Take a sum on each transversal, keeping all leading batch dimensions."""
    assert m.shape[-2:] == (3, 3)
    out = m[..., np.arange(3), swaps()].sum(-1)
    assert np.array_equal(out.sum(-1), m.sum((-1, -2)))
    return out


def best_prefix(x, k):
    """All size-k optimum values in each prefix of x of length at least k."""
    heap, value, out = [], 0, []
    for v in x:
        v = int(v)
        heapq.heappush(heap, v)
        value += v
        if len(heap) > k:
            value -= heapq.heappop(heap)
        if len(heap) == k:
            out.append(value)
    return np.array(out, dtype=np.int64)


def quota(scores, maximize=True):
    """Select one column per row using each 1/3 of the time, in O(n log n).

    Sort by decreasing u_0-u_1. An inversion between choices 0 and 1 can be
    exchanged without decreasing the objective. Hence some optimum has a cut
    separating the two. Choice 2 is the baseline on either side. Enumerate all
    cuts and take the best k gains from each side with two heap sweeps.
    """
    assert scores.shape[1:] == (3,) and np.issubdtype(scores.dtype, np.integer)
    k, rem = divmod(len(scores), 3)
    assert not rem
    if not k:
        return np.zeros(0, int), 0
    u = scores.astype(np.int64) * (1 if maximize else -1)
    order = np.argsort(u[:, 1] - u[:, 0], kind="stable")
    a, b, c = u[order].T
    left, right = a - c, b - c
    cut_values = best_prefix(left[:2*k], k) + best_prefix(right[::-1][:2*k], k)[::-1]
    cut = k + int(cut_values.argmax())
    pick = np.full(len(u), 2)
    pick[order[:cut][np.argsort(-left[:cut], kind="stable")[:k]]] = 0
    pick[order[cut:][np.argsort(-right[cut:], kind="stable")[:k]]] = 1
    assert (np.bincount(pick, minlength=3) == k).all()
    assert u[np.arange(len(u)), pick].sum() == c.sum() + cut_values.max()
    return pick, int(scores[np.arange(len(u)), pick].sum())


def cohort(rows, unique=False):
    assert len({str(r["id"]) for r in rows}) == len(rows)
    z, key, length, distinct = [], [], [], []
    for row in rows:
        domain, = [i for i, s in enumerate(DOMAINS) if row["domain"].startswith(s)]
        z.append(domain)
        key.append(sha256(("rm-style/v1/" + str(row["id"])).encode()).hexdigest())
        ans = row["chosen"] + row["rejected"]
        length.append([len(s) for s in ans])
        distinct.append(len(set(ans)) == 6)
    inc = np.array(distinct) if unique else np.ones(len(rows), bool)
    return inc, np.asarray(z)[inc], np.asarray(key)[inc], np.asarray(length)[inc]


def groups(z, key, length, finer=False):
    """Groups enter in predetermined order, with a fixed full-grid remainder."""
    assert len(set(key)) == len(key) == len(z)
    blocks = []
    rem = []
    for k in range(len(DOMAINS)):
        ids = np.flatnonzero(z == k)
        assert len(ids)
        if finer:
            ids = ids[np.lexsort((key[ids], length[ids].sum(1)))]
        for b in np.array_split(ids, 4 if finer else 1):
            a = b[np.argsort(key[b])]
            r = len(a) % 3
            rem.extend(a[:r])
            if len(a) > r:
                blocks.append(a[r:])
    rem = np.asarray(rem, int)
    assert sorted(np.concatenate([rem, *blocks])) == list(range(len(z)))
    return blocks, rem


def grid(scores, mode="strict"):
    """Return doubled counts, indexed by row, model, chosen and rejected."""
    assert scores.ndim == 3 and scores.shape[2] == 6 and np.isfinite(scores).all()
    delta = scores[:, :, :3, None] - scores[:, :, None, 3:]
    t = {"strict": 0, "half": 0, "near": 0.05}[mode]
    draw = abs(delta) <= t
    wins = 2 * (delta > t) + int(mode == "half") * draw
    return wins.astype(np.int64), draw


def report_grid(w, draw, z, mask):
    by = {}
    subsets = dict(all=np.ones((3, 3), bool), hard=np.triu(np.ones((3, 3), bool), 1),
                   easy=np.tril(np.ones((3, 3), bool), -1), normal=np.eye(3, dtype=bool))
    for k, d in enumerate(DOMAINS):
        rows = z == k
        a = w[rows].mean(axis=0) / 2
        by[d] = dict(n=int(rows.sum()), ties=draw[rows].sum((0, 2, 3)).tolist(),
                     accuracy={s: a[:, m].mean(1).tolist() for s, m in subsets.items()},
                     matrix=a.tolist(), distinct=int(mask[rows].sum()))
    return by


def units(z):
    # A full record gets the sum of the three 0..6 counts. A thinned one
    # gets three times its chosen 0..6 count, also out of 18.
    totals = np.bincount(z)
    base = lcm(*totals.tolist())
    weight = (base // totals)[z]
    denom = len(totals) * 18 * base
    assert 2 * denom < 2**62
    return weight, denom


def realized(points, choices):
    assert choices.shape == (len(points),) and np.isin(choices, [-1, 0, 1, 2]).all()
    take = 3 * points[np.arange(len(choices)), :, choices]
    return np.where((choices < 0)[:, None], points.sum(2), take)


def assignment(d, blocks, hi):
    mark = np.full(len(d), -1)
    for ix in blocks:
        mark[ix] = quota(d[ix], hi)[0]
    return mark


def common_tests(p, w, denom, length, blocks):
    gap = triple(abs(length[:, :3, None] - length[:, None, 3:]))
    out = {"grid": p.sum(2)}
    out.update({f"swap_{s}": 3*p[:, :, i] for i, s in enumerate(("01", "02", "12"))})
    for tag, hi in (("nearest", False), ("farthest", True)):
        out[tag] = realized(p, assignment(gap, blocks, hi))
    numer = {k: v.T @ w for k, v in out.items()}
    assert np.array_equal(sum(numer[f"swap_{s}"] for s in ("01", "02", "12")), 3*numer["grid"])
    return {k: (v/denom).tolist() for k, v in numer.items()}, numer


def exact(p, w, denom, blocks, delta, a, b):
    """Sharp high and low contrast, with actual feasible paired model scores."""
    ends = {}
    masks = []
    for tag, hi in (("lower", False), ("upper", True)):
        marks = assignment(delta, blocks, hi)
        masks.append(marks)
        values = realized(p[:, [a, b]], marks)
        num = values.T @ w
        gap = int(num[0] - num[1])
        ends[tag] = dict(gap=gap/denom, numerator=gap, scores=(num/denom).tolist())
    ends["different"] = int((masks[0] != masks[1]).sum())
    ends["reversible"] = ends["lower"]["numerator"] < 0 < ends["upper"]["numerator"]
    return ends


def histogram(delta, z, blocks):
    selected = np.zeros(len(z), dtype=bool)
    out = {}
    for ix in blocks:
        domain = DOMAINS[z[ix[0]]]
        assert np.all(z[ix] == z[ix[0]]) and domain not in out
        selected[ix] = True
        c = Counter(tuple(int(t) for t in row) for row in delta[ix])
        out[domain] = [[*k, int(c[k])] for k in sorted(c)]
    unassigned = {d: int(delta[(z == k) & ~selected].sum()) for k, d in enumerate(DOMAINS)}
    return dict(histogram=out, full_remainders=unassigned)


def variance(delta, blocks, w):
    """Conditional variance of the integer numerator under uniform balanced assignment."""
    tot = 0.0
    for ix in blocks:
        n = len(ix)
        assert n % 3 == 0 and n > 1 and np.all(w[ix] == w[ix[0]])
        q = delta[ix]
        # Row-centered deviations measured in numerator units before domain weighting.
        c = 3 * q - q.sum(1)[:, None]
        # Finite population covariance includes negative dependence between rows.
        tot += int(w[ix[0]])**2 * float(n*(c*c).sum() - (c.sum(0)**2).sum()) / (3*(n-1))
    return tot


def random_scores(p, w, blocks, draws=DRAWS, seed=SEED):
    """Common randomization across models, independent balanced labels across groups."""
    rng = np.random.Generator(np.random.PCG64(seed))
    scores = np.tile(w @ p.sum(2), (draws, 1))
    for ix in blocks:
        n = len(ix)
        base = np.repeat(np.arange(3, dtype=np.int8), n//3)
        m = int(w[ix[0]]) * (3 * p[ix] - p[ix].sum(2, keepdims=True))
        for i in range(0, draws, 512):
            q = scores[i:i+512]
            labels = rng.permuted(np.broadcast_to(base, (len(q), n)), axis=1)
            q += m[np.arange(n), :, labels].sum(1)
    return scores


def interval(x, n):
    """Wilson confidence limits describe the simulation error only."""
    z = 1.959963984540054
    u = x/n
    d = 1 + z*z/n
    m = (u + z*z/(2*n))/d
    half = z*sqrt(u*(1-u)/n + z*z/(4*n*n))/d
    return [max(0.0, m-half) if x else 0.0, min(1.0, m+half) if x < n else 1.0]


def calibration(vals, ref, theoretical, denom):
    n = len(vals)
    changed = int(np.sum(np.sign(vals)*np.sign(ref) < 0))
    sd = sqrt(max(theoretical, 0.0))
    return dict(
        n=n, lower=int(np.sum(vals < 0)), upper=int(np.sum(vals > 0)),
        equal=int(np.sum(vals == 0)), strict_flips=changed,
        flip_ci95=interval(changed, n), mean_shift=float(vals.mean()-ref)/denom,
        quantiles=(np.quantile(vals, [0.025, 0.975])/denom).tolist(),
        sd=float(sd/denom), simulated_sd=float(vals.std()/denom),
        centered_second=float(np.mean(((vals-ref)/denom)**2)),
    )


def panel(rows, scores, names, mode="strict", unique=False, draws=DRAWS):
    keep, z, key, length = cohort(rows, unique)
    a = np.asarray(scores)[keep]
    assert a.shape == (len(z), len(names), 6)
    win, tie = grid(a, mode)
    p = triple(win)
    w, denom = units(z)
    blocks, rem = groups(z, key, length)
    fine, extra = groups(z, key, length, True)
    tests, numer = common_tests(p, w, denom, length, blocks)
    by = report_grid(win, tie, z, cohort(rows, True)[0][keep])
    assert np.allclose(np.mean([t["accuracy"]["all"] for t in by.values()], 0), tests["grid"])
    sample = random_scores(p, w, blocks, draws) if draws else None
    results = {}
    for i, j in combinations(range(len(names)), 2):
        delta = p[:, i] - p[:, j]
        base = int(numer["grid"][i] - numer["grid"][j])
        common = {k: int(v[i] - v[j])/denom for k, v in numer.items()}
        bound = exact(p, w, denom, blocks, delta, i, j)
        quartile = exact(p, w, denom, fine, delta, i, j)
        free = [int(3 * w @ f(delta, axis=1))/denom for f in (np.min, np.max)]
        assert free[0] <= bound["lower"]["gap"] <= base/denom <= bound["upper"]["gap"] <= free[1]
        assert quartile["lower"]["gap"] <= base/denom <= quartile["upper"]["gap"]
        for k in ("nearest", "farthest"):
            assert bound["lower"]["gap"] <= common[k] <= bound["upper"]["gap"]
        record = dict(common=common, bounds=bound, quartile=quartile, free=free, numerator=base)
        if mode == "strict" and not unique:
            record["certificate"] = histogram(delta, z, blocks)
        if sample is not None:
            r = sample[:, i] - sample[:, j]
            record["random"] = calibration(r, base, variance(delta, blocks, w), denom)
        results[f"{names[i]}_{names[j]}"] = record
    return dict(n=len(z), mode=mode, six_distinct=unique, denominator=denom, domains=by,
                counts=[len(b) for b in blocks], full_remainder=len(rem),
                quota_by_length=[len(b) for b in fine], length_remainder=len(extra),
                models=list(names), score=tests, pairs=results)
