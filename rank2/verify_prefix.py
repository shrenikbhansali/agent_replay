"""Check sparse full-pool ranking witnesses against the original mean at each anchor.

verify(panel, orders, anchors, digits, h) consumes the cuts once. The lower band
comes first. All rates in the output are probabilities. Integer strings record
exact numerators and denominators before converting display fields to float.
No search code, numerical optimizer or floating-point utility calculation.
"""
from collections import Counter, defaultdict
from math import comb, factorial, isfinite
from numbers import Integral

from rank2.verify_bands import digest, maximum_total, require, rotate, scale


def integer(x, minimum, maximum=None):
    require(isinstance(x, Integral) and not isinstance(x, bool), "noninteger input")
    x = int(x)
    require(x >= minimum and (maximum is None or x <= maximum), "index or parameter out of range")
    return x


def rounded(num, den, digits):
    """Return the displayed percent in integer units of 10^(-digits) percentage points."""
    if digits is None:
        return num  # The original and changed numerator share a denominator.
    q, r = divmod(num * 10**(digits+2), den)
    return q + int(2*r > den or (2*r == den and q % 2 == 1))


def rank_masses(word, unit):
    """Under uniform tie priority each tied slot position has the same mean grade."""
    result = []
    for p, f in word:
        value, remainder = divmod(p*unit, p+f)
        require(remainder == 0, "nonintegral tie scale")
        result.extend([value]*(p+f))
    return tuple(result)


def rows(x):
    """Retain original weak orders, including every duplicate slot in its tie."""
    n, t, j = x.s.shape
    require(n >= 1 and t >= 2 and j >= 2 and len(x.models) == len(set(x.models)) == j
            and len(x.strata) == n and x.y.shape == x.same.shape == (n, t), "panel shape")
    unit = scale(t)
    pooled = [[0]*t for _ in range(j)]
    records = []
    for r in range(n):
        y, s, same = (z[r].tolist() for z in (x.y, x.s, x.same))
        require(len(y) == len(s) == len(same) == t and all(v in (0, 1) for v in y),
                "grade shape or values")
        for i, z in enumerate(same):
            require(type(z) is int and 0 <= z <= i and same[z] == z and y[i] == y[z]
                    and s[i] == s[z], "inconsistent duplicate cache or grade")
            require(len(s[i]) == j and all(isfinite(v) for v in s[i]), "invalid scores")
        group = (str(x.strata[r]), int(sum(y)))
        words = []
        for model in range(j):
            partition = defaultdict(lambda: [0, 0])
            for flag, slot in zip(y, s):
                partition[slot[model]][0 if flag else 1] += 1
            word = tuple(tuple(partition[z]) for z in sorted(partition, reverse=True))
            vector = rank_masses(word, unit)
            for i, v in enumerate(vector):
                pooled[model][i] += v
            words.append((word, vector))
        records.append((group, words))
    return pooled, records


def replay(moves, model, records, t, h, unit):
    """Check a single model in one band. All cuts refer to the original rows."""
    shifts, seen = Counter(), set()
    delta = [0]*t
    cells = largest = 0
    proof = []
    require(not isinstance(moves, (str, bytes, dict)), "invalid edit sequence")
    try:
        for move in moves:
            require(not isinstance(move, (str, bytes, dict, set, frozenset)), "invalid cut pair")
            row, cut = move
            row = integer(row, 0, len(records)-1)
            cut = integer(cut, 1, t-1)
            require(row not in seen, "row reused")
            seen.add(row)
            cost = min(cut, t-cut)
            require(cost <= h, "edit cap exceeded")
            cells += cost
            largest = max(largest, cost)
            group, words = records[row]
            word, before = words[model]
            # rotate checks the whole-block boundary, exact smaller-side
            # realization and each doubled pair-credit rectangle on this row.
            other, shift = rotate(word, cut)
            after = rank_masses(other, unit)
            require(after == before[cut:] + before[:cut], "rotated ranks")
            passes, rem = divmod(sum(before[:cut]), unit)
            require(rem == 0 and shift == 2*(cut*group[1] - t*passes), "prefix pair shift")
            shifts[group] += shift
            for i, (a, b) in enumerate(zip(after, before)):
                delta[i] += a-b
            proof.append([row, cut])
    except TypeError as exc:
        raise ValueError("malformed edit iterable") from exc
    require(not any(shifts.values()), "nonzero stratum shift")
    require(sum(delta) == sum(i*v for i, v in enumerate(delta)) == 0, "K=1,2 changed")
    return delta, cells, largest, sorted(proof)


def totals(vector, coefficients):
    # Index zero is unused. A strict rank i wins iff the other k-1 slots
    # come from its t-i-1 lower slots. Expectation over tie refinements is linear.
    return [0] + [sum(v*w for v, w in zip(vector, row)) for row in coefficients]


def verify(panel, orders, anchors, digits, h):
    """Replay a J by J array of sparse witnesses for every strict full-pool order.

    orders[band][model] is any iterable of (zero-based row, prefix length)
    pairs. Each row occurs at most once in that iterable. digits=None demands
    exact equality at the supplied budgets. Otherwise round the original and
    edited means separately as percentages, using nearest with ties to even.
    h bounds changed slots per edited row. Invalid witnesses raise ValueError.
    """
    x = panel.cached()
    n, t, j = x.s.shape
    h = integer(h, 0)
    if digits is not None:
        digits = integer(digits, 0)
    anchors = [integer(a, 1, t) for a in anchors]
    require(len(set(anchors)) == len(anchors), "duplicate anchor")
    require(isinstance(orders, (list, tuple)) and len(orders) == j, "band count")
    unit = scale(t)
    budgets = range(1, t+1)
    den = [0] + [unit*n*comb(t, k) for k in budgets]
    coefficients = [tuple(comb(t-i-1, k-1) for i in range(t-k+1)) for k in budgets]
    pooled, records = rows(x)
    original = [totals(v, coefficients) for v in pooled]
    maxima = [0]*(t+1)
    levels, slots, counts, caps, proof = [], [], [], [], []
    for band in orders:
        require(isinstance(band, (list, tuple)) and len(band) == j, "model count")
        values, cells, edited, row_cap, cuts = [], [], [], [], []
        for a, moves in enumerate(band):
            delta, cost, largest, indexed = replay(moves, a, records, t, h, unit)
            shifts = totals(delta, coefficients)
            cur = [v+d for v, d in zip(original[a], shifts)]
            for k in budgets:
                require(0 <= cur[k] <= den[k], "utility outside [0,1]")
                maxima[k] = max(maxima[k], abs(shifts[k]))
            for k in anchors:
                require(rounded(cur[k], den[k], digits) == rounded(original[a][k], den[k], digits),
                        f"anchor mismatch at K={k}")
            values.append(cur[t])
            cells.append(cost)
            edited.append(len(indexed))
            row_cap.append(largest)
            cuts.append(indexed)
        levels.append(values)
        slots.append(cells)
        counts.append(edited)
        caps.append(row_cap)
        proof.append(cuts)

    # Strict even when the two band extrema would use the very same model.
    gaps = [min(hi)-max(lo) for lo, hi in zip(levels, levels[1:])]
    require(min(gaps) > 0, "overlapping bands")
    # Distinct adjacent models are necessary in any actual permutation.
    attainable = [min(hi[a]-lo[b] for a in range(j) for b in range(j) if a != b)
                  for lo, hi in zip(levels, levels[1:])]
    d = den[t]
    per_model = [dict(max_cells=max(b[a] for b in slots), max_rows=max(b[a] for b in counts),
                      max_row_edits=max(b[a] for b in caps)) for a in range(j)]
    bands = [[str(min(v)), str(max(v)), max(c), max(r)]
             for v, c, r in zip(levels, slots, counts)]
    return dict(n=n, t=t, j=j, anchors=anchors, digits=digits, h=h, rankings=factorial(j),
                source=panel.fingerprint(), sha256=digest(proof),
                d=str(d), bands=bands,
                min_gap=min(gaps)/d, min_gap_num=str(min(gaps)),
                lead=gaps[-1]/d, lead_num=str(gaps[-1]),
                worst_gap=min(attainable)/d, worst_gap_num=str(min(attainable)),
                worst_lead=attainable[-1]/d, worst_lead_num=str(attainable[-1]),
                max_cells=max(map(max, slots)), max_rows=max(map(max, counts)),
                per_model=per_model, total_cells=maximum_total(slots),
                total_model_rows=maximum_total(counts),
                max_abs_departure={str(k): maxima[k]/den[k] for k in budgets},
                max_abs_num={str(k): str(maxima[k]) for k in budgets},
                denominators={str(k): str(den[k]) for k in budgets})
