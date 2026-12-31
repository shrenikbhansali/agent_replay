"""Small synthetic checks and row diagnostics for information.md.

Input order is frozen historical priority, with highest priority first. Use one
row per (item, judge). Scores are higher-is-better. Grades are binary. No I/O.
Run python3 -B -m rank2.information from the repository root.
"""

from fractions import Fraction as F
from itertools import permutations, product
from math import isfinite


def _validate(q, covered, short):
    if len(q) != len(covered) or not 1 <= short < len(q):
        raise ValueError("require aligned vectors and a proper nonempty prefix")
    if not all(c in (0, 1) for c in covered) or not all(isfinite(x) for x in q):
        raise ValueError("need finite scores and binary support")


def _top(scores, items):
    return max(items, key=lambda j: (scores[j], -j))


def _class_top(q, covered, width, status):
    winners = (j for j in range(width) if covered[j] == status)
    return max(winners, key=lambda j: (q[j], -j), default=None)


def support_pairs(q, covered, short=4, favorable=True):
    """All (short, full) winner pairs compatible with equation (5)."""
    _validate(q, covered, short)

    def possible(width):
        matched = _class_top(q, covered, width, 1)
        other = (_top(q, range(width)) if favorable else
                 _class_top(q, covered, width, 0))
        return {matched, other} - {None}

    return {(s, a) for s in possible(short) for a in possible(len(q))
            if a == s or a >= short}


def bonus_feasible(q, covered, short, pair):
    """Can one finite nonnegative additive bonus reproduce this pair?

    Exact on rational inputs. Use tie-preserving numeric comparisons when applying
    to stored floating scores. No tolerance is silently added.
    """
    _validate(q, covered, short)
    lo, hi, strict_lo, strict_hi = 0, None, False, False
    for width, winner in zip((short, len(q)), pair, strict=True):
        if winner not in range(width):
            return False
        for j in range(width):
            strict = j < winner
            slope = int(covered[winner]) - int(covered[j])
            rhs = q[j] - q[winner]
            if not slope:
                if rhs > 0 or (rhs == 0 and strict):
                    return False
            elif slope == 1:
                if rhs > lo:
                    lo, strict_lo = rhs, strict
                elif rhs == lo:
                    strict_lo |= strict
            else:
                if hi is None or -rhs < hi:
                    hi, strict_hi = -rhs, strict
                elif -rhs == hi:
                    strict_hi |= strict
    return (hi is None or hi > lo or
            (hi == lo and not strict_lo and not strict_hi))


def row_terms(grades, q, evidence, covered, short=4, easy_small=(), easy_full=()):
    """Compute weighted-mean-ready observables for one judge on one item.

    easy_small and easy_full are optional zero-based winner indices of extra
    policy baselines at their respective widths. By default the hindsight
    comparison includes only the two within-class winners of Q. Supply the
    preregistered historical, vote, containment and length choices separately.
    """
    _validate(q, covered, short)
    if (len(grades) != len(q) or len(evidence) != len(q)
            or not all(isfinite(x) for x in evidence)
            or not all(g in (0, 1) for g in grades)):
        raise ValueError("need aligned finite scores and binary grades")
    g = tuple(map(int, grades))
    out, q_winners, e_winners = {}, [], []
    for width, name, extra in ((short, "s", easy_small), (len(q), "a", easy_full)):
        extra = tuple(extra)
        if any(j not in range(width) for j in extra):
            raise ValueError("easy policy used an ineligible answer")
        old = _top(q, range(width))
        new = _top(evidence, range(width))
        q_winners.append(old)
        e_winners.append(new)
        within = _class_top(q, covered, width, covered[new])
        union = {_class_top(q, covered, width, c) for c in (0, 1)} - {None}
        union.update(extra)
        oracle = max(g[j] for j in union)
        v, w, feasible = g[old], g[new], max(g[:width])
        out.update({f"{name}_q": v, f"{name}_e": w, f"{name}_oracle": feasible,
                    f"{name}_miss": feasible - v, f"{name}_repair": (1 - v) * w,
                    f"{name}_damage": v * (1 - w),
                    f"{name}_status": g[within] - v,
                    f"{name}_within": w - g[within],
                    f"{name}_within_change": int(within != new),
                    f"{name}_easy_oracle": oracle,
                    f"{name}_novel_hit": (1 - oracle) * w,
                    f"{name}_easy_only": oracle * (1 - w)})
    for mode, picks in (("q", q_winners), ("e", e_winners)):
        s, a = picks
        assert a == s or a >= short
        possible = out["s_oracle"]
        out.update({f"d_{mode}": g[a] - g[s],
                    f"new_{mode}": (1 - possible) * g[a],
                    f"fix_{mode}": possible * (1 - g[s]) * g[a],
                    f"loss_{mode}": g[s] * (1 - g[a])})
    out["coverage"] = out["a_oracle"] - out["s_oracle"]
    out["interaction"] = out["d_e"] - out["d_q"]
    for favorable, name in ((True, "boost"), (False, "free")):
        pairs = support_pairs(q, covered, short, favorable)
        out[f"{name}_outside"] = int(tuple(e_winners) not in pairs)
        out.update(_six([(g[s], g[a]) for s, a in pairs], name))
    return out


def _six(points, name):
    stats = {}
    for axis, values in (("_s", [s for s, a in points]),
                         ("_a", [a for s, a in points]),
                         ("", [a - s for s, a in points])):
        stats[f"{name}{axis}_lo"] = min(values)
        stats[f"{name}{axis}_hi"] = max(values)
    return stats


def attainable(stats, small, full, name="free", tol=0):
    """Equation (5a) for mean payoffs and the indicated interleaving class."""
    return all(stats[f"{name}{axis}_lo"] - tol <= value <= stats[f"{name}{axis}_hi"] + tol
               for axis, value in (("_s", small), ("_a", full), ("", full - small)))


def protected_expansion(stats, floor, name="free"):
    """Equation (5b) with a shortlist floor. None means the floor is infeasible."""
    if floor > stats[f"{name}_s_hi"]:
        return None
    return min(stats[f"{name}_hi"], stats[f"{name}_a_hi"] - floor)


def summarize(rows, weights=None):
    """Pooled rates and transferable effect interval in fractions of one point.

    For equal-weight synthetic inputs use Fraction. With floating weights the
    results use ordinary floating arithmetic. Resample at the component level
    outside this function. Do not average row-level or judge-specific ratios.
    """
    rows = list(rows)
    weights = [F(1)] * len(rows) if weights is None else list(weights)
    if (not rows or len(rows) != len(weights) or
            any(w < 0 or not isfinite(w) for w in weights) or not sum(weights)):
        raise ValueError("invalid weights or no rows")
    mass = sum(weights)
    mean = {k: sum(w * r[k] for w, r in zip(weights, rows)) / mass
            for k in rows[0]}
    for name in ("s", "a"):
        for event, given, rate in (("repair", "miss", "r"), ("damage", "q", "d")):
            count = mean[f"{name}_{given}"]
            mean[f"{name}_{rate}"] = (mean[f"{name}_{event}"] / count if count else None)
    lo = hi = mean["a_q"] - mean["s_e"]
    for rate, exposure in (("s_r", mean["a_miss"]), ("s_d", -mean["a_q"])):
        if mean[rate] is None:
            lo += min(0, exposure)
            hi += max(0, exposure)
        else:
            lo += mean[rate] * exposure
            hi += mean[rate] * exposure
    mean["transfer"] = (lo, hi)
    mean["residual"] = (mean["d_e"] - hi, mean["d_e"] - lo)
    return mean


def capped(old, added, short=4):
    """Return small-cap value, full-cap value and their difference in each family.

    old and added contain (width, policy payoff). Use either a population example
    or a descriptive frontier. Held-out maxima are not deployable estimates.
    """
    old, added = tuple(old), tuple(added)

    def frontier(options):
        small = max(v for r, v in options if r <= short)
        full = max(v for _, v in options)
        return small, full, full - small

    return frontier(old), frontier(old + added)


def ideal_interval(mu, short):
    """Prior expansion, sharp lower and upper after refinement, given means."""
    if not 1 <= short < len(mu) or any(not 0 <= v <= 1 for v in mu):
        raise ValueError("invalid means or prefix")
    s, b = mu[:short], mu[short:]
    return (max(0, max(b) - max(s)), max(0, max(b) - sum(s)),
            min(1 - max(s), sum(b)))


def _info_values(rows, short):
    """Rows contain (weight, signal, grade vector)."""
    bins, total = {}, 0
    for p, signal, y in rows:
        v = bins.setdefault(signal, [0] * len(y))
        total += p
        for j in range(len(y)):
            v[j] += p * y[j]
    full = len(next(iter(bins.values())))
    return tuple(sum(max(v[:width]) for v in bins.values()) / total
                 for width in (short, full))


def _test_support():
    m = 4
    orders = list(permutations(range(m)))  # scores, higher ranks first
    for c in product((0, 1), repeat=m):
        for q in orders:
            for favorable in (False, True):
                valid = [e for e in orders if all(e[i] > e[j]
                         for i in range(m) for j in range(m)
                         if q[i] > q[j] and (c[i] == c[j] or favorable and c[i] > c[j]))]
                for h in range(1, m):
                    observed = {(_top(e, range(h)), _top(e, range(m))) for e in valid}
                    assert support_pairs(q, c, h, favorable) == observed
    for q in product((0, 1, 2), repeat=3):
        for c in product((0, 1), repeat=3):
            for h in (1, 2):
                # Integer score differences. A half-grid visits all open
                # intervals, tied thresholds, and a representative above all.
                actual = set()
                for t in range(6):
                    scores = [2 * x + t * z for x, z in zip(q, c)]
                    actual.add((_top(scores, range(h)), _top(scores, range(3))))
                feasible = {(s, a) for s in range(h) for a in range(3)
                            if bonus_feasible(q, c, h, (s, a))}
                assert feasible == actual <= support_pairs(q, c, h)


def _test_accounting():
    records = []
    for g in product((0, 1), repeat=4):
        for c in product((0, 1), repeat=4):
            for e in permutations(range(4)):
                # Mixed strict rankings and ties, including a tie across cutoff.
                q = (2, 1, 2, 3)
                d = row_terms(g, q, e, c, 2, [0], [1])
                for z in "qe":
                    assert d[f"d_{z}"] == d[f"new_{z}"] + d[f"fix_{z}"] - d[f"loss_{z}"]
                    assert d[f"d_{z}"] == (d["coverage"] + d["s_oracle"] -
                                            d[f"s_{z}"] - d["a_oracle"] + d[f"a_{z}"])
                for m in "sa":
                    err = d[f"{m}_e"] - d[f"{m}_q"]
                    assert err == d[f"{m}_repair"] - d[f"{m}_damage"]
                    assert err == d[f"{m}_status"] + d[f"{m}_within"]
                    assert (d[f"{m}_e"] - d[f"{m}_easy_oracle"] ==
                            d[f"{m}_novel_hit"] - d[f"{m}_easy_only"])
                    if d[f"{m}_novel_hit"]:
                        assert d[f"{m}_within_change"]
                if not d["free_outside"]:
                    assert d["free_lo"] <= d["d_e"] <= d["free_hi"]
                    assert d["a_within"] == d["s_within"] == 0
                if e == (1, 0, 3, 2):
                    records.append(d)
    avg = summarize(records, [F(i) for i in range(1, len(records) + 1)])
    assert None not in (avg["s_r"], avg["s_d"], avg["a_r"], avg["a_d"])
    prediction = ((1 - avg["s_r"] - avg["s_d"]) * avg["d_q"] +
                  avg["s_r"] * avg["coverage"])
    residual = ((avg["a_r"] - avg["s_r"]) * avg["a_miss"] -
                (avg["a_d"] - avg["s_d"]) * avg["a_q"])
    assert (prediction,) * 2 == avg["transfer"]
    assert (residual,) * 2 == avg["residual"]
    missing = summarize([row_terms([0, 1], [1, 0], [0, 1], [0, 1], 1)])
    assert missing["s_r"] is None and missing["s_d"] is None
    assert missing["transfer"] == (0, 1)


def _test_envelope():
    # Every nonempty corner set obeying the off-diagonal implication.
    corners = list(product((0, 1), repeat=2))
    shapes = []
    for mask in range(1, 16):
        points = {p for i, p in enumerate(corners) if (mask >> i) & 1}
        if {(1, 0), (0, 1)} <= points:
            if len(points) < 4:
                continue
        shapes.append(points)
    for left, right in product(shapes, repeat=2):
        # Weighted sum of two independently chosen grade pairs, scaled by 3.
        points = {(s + 2 * t, a + 2 * b) for s, a in left for t, b in right}
        bounds = _six(list(points), "free")
        # All vertices are intersections of x, y and y-x integer levels.
        # Test these corners against deterministic combinations directly.
        for x, y in product(range(4), repeat=2):
            if not attainable(bounds, x, y):
                continue
            active = sum(value in (bounds[f"free{axis}_lo"], bounds[f"free{axis}_hi"])
                         for axis, value in (("_s", x), ("_a", y), ("", y - x)))
            if active >= 2:
                assert (x, y) in points
        for half in range(8):
            floor = F(half, 2)
            # Explicitly enumerate original points and every edge clipped by floor.
            values = [y - x for x, y in points if x >= floor]
            for (x, y), (u, v) in product(points, repeat=2):
                if x < floor < u:
                    values.append(y + (v - y) * (floor - x) / (u - x) - floor)
            assert protected_expansion(bounds, floor) == max(values, default=None)


def _test_identical_repair():
    tables = []
    for novel in (True, False):
        rows = []
        for i in range(1, 17):
            g = [i <= 10, i <= 11, i <= 12, 0, i <= 8, i > 8, 0]
            q = [6, 5, 4, 3, 7, 1, 0]
            hit = i > 12 if novel else 8 < i <= 12
            best = 4 if i <= 8 else (5 if hit else 6)
            e = [5, 6, 4, 3, 2, 1, 0]
            e[best] = 7
            rows.append(row_terms(g, q, e, [0, 1, 1, 0, 0, 1, 0]))
        t = summarize(rows)
        assert t["s_r"] == t["a_r"] == F(1, 2)
        assert t["s_d"] == t["a_d"] == 0 and t["coverage"] == F(1, 4)
        assert t["d_q"] == -F(2, 16) and t["d_e"] == F(1, 16)
        assert t["transfer"] == (F(1, 16),) * 2 and t["residual"] == (0, 0)
        tables.append(t)
    assert tables[0]["new_e"] == F(1, 4) and tables[1]["new_e"] == 0


def _test_caps():
    for values in product(range(3), repeat=6):
        old = tuple(zip((1, 2, 4), values[:3]))
        new = tuple(zip((1, 2, 4), values[3:]))
        before, after = capped(old, new, 2)
        lhs = after[2] > before[2]
        assert lhs == any(r > 2 and v > before[1] + after[0] - before[0] for r, v in new)
        e = max(v for r, v in new if r > 2)
        # Necessity of (7) here uses the best available small anchor.
        assert lhs == all(e + before[0] > u + v for _, u in old for r, v in old + new if r <= 2)
    before, after = capped([(1, 1), (4, 1), (31, F(1, 2))], [(4, 0), (31, F(1, 4))])
    assert before[2] == after[2] == 0


def _test_ideal():
    den = 3
    for counts in product(range(den + 1), repeat=4):
        mu = [F(j, den) for j in counts]
        for h in (1, 2, 3):
            prior, low, high = ideal_interval(mu, h)
            assert 0 <= low <= prior <= high <= 1
            assert low - prior >= F(1, h) - 1
            assert high - prior <= F(4 - h, 5 - h)
            for lower in (False, True):
                rows = []
                for t in range(den):
                    offset, y = 0, []
                    for j, size in enumerate(counts):
                        if (j < h) == lower:
                            y.append(int((t - offset) % den < size))
                            offset += size
                        elif lower:
                            y.append(int(t < size))
                        else:
                            y.append(int(t >= den - size))
                    rows.append((F(1, den), t, y))
                assert [sum(w * y[j] for w, _, y in rows) for j in range(4)] == mu
                small, full = _info_values(rows, h)
                assert full - small == (low if lower else high)
    # One fixed population. The question identifies the favored challenger.
    base, short_signal, full_signal = [], [], []
    for favorite in (2, 3):
        probs = [6, 6, 7, 1] if favorite == 2 else [6, 6, 1, 7]
        for j, p in enumerate(probs):
            y = [int(i == j) for i in range(4)]
            base.append((F(p, 40), favorite, y))
            full_signal.append((F(p, 40), (favorite, j), y))
            for hint in ([j] if j < 2 else [0, 1]):
                short_signal.append((F(p, 40 if j < 2 else 80), (favorite, hint), y))
    assert _info_values(base, 2) == (F(3, 10), F(7, 20))
    assert _info_values(short_signal, 2) == (F(3, 5), F(3, 5))
    assert _info_values(full_signal, 2) == (F(3, 5), 1)


if __name__ == "__main__":
    _test_support()
    _test_accounting()
    _test_envelope()
    _test_identical_repair()
    _test_caps()
    _test_ideal()
    print("information: synthetic checks passed")
