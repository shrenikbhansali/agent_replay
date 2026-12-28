"""Vary the scorer on a fixed population, and bound arbitrary top-tie resolution."""

from fractions import Fraction as Q
from itertools import product
from math import gcd, lcm, prod
import numpy as np
import binary_law as law
from direct_orders import checked_weight, distributions
from keyfree import frequencies

MAX = 2048


def weight(choices):
    return checked_weight(distributions(frequencies(choices)))


def mix(h, t):
    return [
        law.interval((2 * a + d) / 3, (2 * b + e) / 3)
        for (a, b, *_), (d, e, *_) in zip(h, t, strict=True)
    ]


def means(s):
    den = lcm(*map(len, s))
    return [Q(int(v), den) for v in sum(z.sum(0) * (den // len(z)) for z in s)]


def apply(rows, w, b, a, cuts):
    u, v = zip(*w, strict=True)
    _, h = law.product(rows, cuts, b, a, u)
    _, t = law.product(rows, cuts, b, a, v)
    return mix(h, t)


def compare(cases, b, mode, original=None):
    if not cases:
        return None
    rows = [x["score"][mode] for x in cases]
    w = [weight(x["keys"][mode]) for x in cases]
    mu = means(rows)
    a = max((j for j in range(len(mu)) if j != b), key=lambda j: mu[j])
    n = len(cases)
    cuts = [1, (n + 99) // 100, (n + 49) // 50]
    _, independent = law.product(rows, cuts, b, a, None)
    band = [law.interval(x, y) for x, y, _ in independent]
    closed = apply(rows, w, b, a, cuts)
    kept = closed if original is None else apply(rows, original, b, a, cuts)
    eligible = mu[a] > mu[b] and mu.count(mu[a]) == 1 and band[0][1] < 10**14
    return dict(
        n=n,
        means=list(map(str, mu)),
        rival=a,
        rank=1 + sum(x > mu[b] for x in mu),
        independent=band,
        recomputed=closed,
        frozen=kept,
        eligible=eligible,
        success=eligible and closed[0][0] > 5 * 10**14,
        transferred=eligible and kept[0][0] > 5 * 10**14,
    )


def completions(z):
    """Highest frequency branch keeps track of original answer identities, not letters."""
    opt = z["options"]
    if prod(map(len, opt)) > MAX:
        return None
    weights = []
    for x in product(*opt):
        labels = np.array(x)
        h, t = weight(labels)
        weights.append((labels == z["valid"], h, t))
    return weights


def minimum(z, b, opponents):
    """For each rival and branch maximize P(loss), minimize P(win) over completions."""
    choices = completions(z)
    y = z["can"][:, opponents].astype("i8")
    if choices is None:
        worst = (z["must"][:, b, None].astype("i8") - y).min(0)
        return [[tuple(int(v == i) for i in (-1, 0, 1)) for v in worst]] * 2, 1
    ok = np.array([hit for hit, _, _ in choices], "i8")
    out = []
    for r in (1, 2):
        w = np.stack([c[r] for c in choices])
        den = w.sum(1)
        # All sums are exactly integral before taking ratios.
        loss = (w * (1 - ok)) @ y
        win = (w * ok) @ (1 - y)
        blocks = []
        for k in range(len(opponents)):
            if len(den) == 1:
                u, v, d = map(int, (loss[0, k], win[0, k], den[0]))
            else:
                # Each unequal ratio differs by >=1/max(den)^2. Check both extrema exactly.
                assert max(den) < 10**6
                uidx = np.argmax(loss[:, k] / den)
                vidx = np.argmin(win[:, k] / den)
                assert (loss[:, k] * den[uidx] <= loss[uidx, k] * den).all()
                assert (win[:, k] * den[vidx] >= win[vidx, k] * den).all()
                d = lcm(int(den[uidx]), int(den[vidx]))
                u = int(loss[uidx, k]) * (d // int(den[uidx]))
                v = int(win[vidx, k]) * (d // int(den[vidx]))
            assert min(u, v, d - u - v) >= 0 and 0 < d < 2**40
            divisor = gcd(d, u, v)
            blocks.append((u // divisor, (d - u - v) // divisor, v // divisor))
        out.append(blocks)
    return out, 0


def envelope(cases, b, cuts):
    m = cases[0]["can"].shape[1]
    others = [j for j in range(m) if j != b]
    kernel, omitted = zip(*(minimum(z, b, others) for z in cases), strict=True)
    ternary = [np.array([-1, 0, 1], np.int64)] * len(cases)
    branch = []
    for r in (0, 1):
        by = [
            law.tails(law.offset_law(ternary, [v[r][j] for v in kernel]), cuts)
            for j in range(len(others))
        ]
        branch.append(
            [(max(Q(0), 1 + sum(q) - len(q)), min(q)) for q in zip(*by, strict=True)]
        )
    return [v[0] for v in mix(*branch)], sum(omitted)


def bound(cases, b, original, policies):
    worst = []
    best = []
    for z in cases:
        h = z["can"].copy()
        h[:, b] = z["must"][:, b]
        g = z["must"].copy()
        g[:, b] = z["can"][:, b]
        worst.append(h)
        best.append(g)
    n = len(cases)
    cuts = [1, (n + 99) // 100, (n + 49) // 50]
    mu = means(best)
    a = max((j for j in range(len(mu)) if j != b), key=lambda j: mu[j])
    _, ind = law.product(best, cuts, b, a, None)
    upper = [law.interval(u, v)[1] for u, v, _ in ind]
    frozen = [v[0] for v in apply(worst, original, b, a, cuts)]
    recomputed, omitted = envelope(cases, b, cuts)
    for z in policies.values():
        for i in range(3):
            assert upper[i] >= z["independent"][i][1]
            assert frozen[i] <= z["frozen"][i][0]
            assert recomputed[i] <= z["recomputed"][i][0]
    return dict(
        rival=a,
        certain_deficit=str(mu[a] - mu[b]),
        independent_cap=upper,
        frozen_floor=frozen,
        recomputed_floor=recomputed,
        overflow=omitted,
    )


def mechanism(cases, b, a, original):
    sets = {"total": [], "pair_unique": [], "target_unique": [], "all_unique": []}
    for z, (h, _) in zip(cases, original, strict=True):
        target = z["score"]["first"][:, b].astype("i8")
        rival = z["score"]["first"][:, a].astype("i8")

        def lift(x):
            return Q(int(h @ x), int(h.sum())) - Q(int(x.sum()), len(x))

        # The two-recheck statistic has the opposite conditional sign.
        w = frequencies(z["keys"]["first"])
        item = [Q(int(x.sum()), len(x)) for x in (target, rival)] + [
            lift(target),
            lift(rival),
            lift(w) / len(w),
        ]
        assert item[-1] >= 0
        sets["total"].append(item)
        if z["degree"][:, b].max() == 1:
            sets["target_unique"].append(item)
            if z["degree"][:, a].max() == 1:
                sets["pair_unique"].append(item)
                if z["degree"].max() == 1:
                    sets["all_unique"].append(item)
    return {
        k: dict(n=len(v), sums=[str(sum(z)) for z in zip(*v, strict=True)])
        for k, v in sets.items()
    }


def report(cases, b):
    masks = np.array([np.max(z["degree"], axis=0) > 1 for z in cases])
    totals = np.concatenate([z["degree"] for z in cases])
    seq = [weight(x["keys"]["first"]) for x in cases]
    pol = {
        k: compare(cases, b, k, None if k == "first" else seq)
        for k in ("first", "last", "index")
    }
    cert = bound(cases, b, seq, pol)
    a = pol["first"]["rival"]
    profiles = mechanism(cases, b, a, seq)
    subset = {}
    for name, mask in (
        ("target", masks[:, b]),
        ("pair", masks[:, b] | masks[:, a]),
        ("any", masks.any(1)),
    ):
        rows = [z for z, tie in zip(cases, mask, strict=True) if not tie]
        subset[name] = compare(rows, b, "first")
    return dict(
        policies=pol,
        certificates=cert,
        subsets=subset,
        profiles=profiles,
        tied_items=masks.sum(0).tolist(),
        tied_orders=(totals > 1).sum(0).tolist(),
        max_degree=totals.max(0).tolist(),
        tied_options=(totals * (totals > 1)).sum(0).tolist(),
        n=len(cases),
    )
