"""Exact scalar PPE pairwise change budgets. No data access or optimizer.

check(values, baseline, groups) accepts joint absolute credit vectors. All
rows carry the same number of comparisons. Each result refers to one pair
of columns and may use a different adversarial change. No simultaneous order
or probability under random sampling is implied.
"""
from bisect import bisect_left, bisect_right
from itertools import accumulate
from math import gcd
from numbers import Integral


def _vector(row, width):
    row = tuple(row)
    if len(row) != width or any(isinstance(x, bool) or not isinstance(x, Integral)
                                or x < 0 for x in row):
        raise ValueError("expected fixed-width vectors of nonnegative integer counts")
    # Convert first to avoid overflow and unsigned subtraction on NumPy inputs.
    return tuple(map(int, row))


def _exact(cards, gap, lower, limit, paired=False):
    """Smallest number of cards giving exact gain gap, possibly after overshoot.

    Each card may be skipped or played once for a listed gain. In paired
    mode a card is a single row margin. Two equally large subsets whose sums
    differ by gap suffice. At minimum cardinality they must be disjoint, since
    deleting any overlap from both preserves the difference and reduces cost.
    """
    offset = -min(min(c) for c in cards)
    # At cost k, store attainable sums shifted by k*offset, then divided by
    # their common factor. The offsets cancel between equal-sized subsets.
    scale = 0
    for c in cards:
        for v in c:
            scale = gcd(scale, v + offset)
    scale = scale or 1
    if paired and gap % scale:
        return None
    width = (max(max(c) for c in cards) + offset) // scale
    # PPE uses small counts. Sparse sets also handle very large integer units
    # without allocating enormous bit vectors.
    sparse = width * limit > 1_000_000
    states = ([{0}] + [set() for _ in range(limit)] if sparse else [1] + [0] * limit)
    best = None
    for i, card in enumerate(cards, 1):
        shifts = [(v + offset) // scale for v in card]
        # Descending cardinality prevents playing the same row twice.
        for k in range(min(i, limit), 0, -1):
            prev, cur = states[k - 1], states[k]
            if sparse:
                cur.update(x + d for d in shifts for x in prev)
            else:
                for d in shifts:
                    cur |= prev << d
                states[k] = cur
            target = gap if paired else gap + k * offset
            if k < lower or target < 0 or target % scale:
                continue
            z = target // scale
            if paired:
                hit = any(x + z in cur for x in cur) if sparse else cur & (cur >> z)
            else:
                hit = z in cur if sparse else (cur >> z) & 1
            if hit:
                if k == lower:
                    return k
                best, limit = k, k - 1
    return best


def _cost(gap, cards, limit=None, paired=False):
    """Thresholds by largest gains. Solve exact equality only on a jump."""
    if paired:
        # For r replacements, drop the r largest margins and give a second
        # copy to the r smallest. These sets are disjoint for r <= floor(n/2).
        margins = sorted(cards)
        limit = len(margins) // 2
        gains = [margins[-1-i] - margins[i] for i in range(limit)]
        # Interleave extremes to encounter a short equality witness early.
        order = [v for i in range(limit) for v in (margins[i], margins[-1-i])]
        if len(margins) % 2:
            order.append(margins[limit])
        cards = [(v,) for v in order]
    else:
        # Keep negative gains for exact ties. Zero-gain edits can be skipped.
        cards = [tuple(v for v in c if v) for c in cards if any(c)]
        cards.sort(key=max, reverse=True)
        limit = len(cards) if limit is None else min(len(cards), limit)
        gains = [max(0, max(c)) for c in cards[:limit]]
    frontier = list(accumulate(gains))
    i, j = bisect_left(frontier, gap), bisect_right(frontier, gap)
    weak = i + 1 if i < limit else None
    strict = j + 1 if j < limit else None
    tie = weak
    if weak is not None and frontier[i] > gap:
        tie = _exact(cards, gap, weak, limit, paired)
    return dict(weak=weak, strict=strict, tie=tie)


def _joint(row_gains, indices):
    """Allow every row of one paid prompt to choose independently, including release."""
    if len(indices) == 1:
        return row_gains[indices[0]]
    reach = {0}
    for i in indices:
        reach = {s + x for s in reach for x in row_gains[i]}
    return reach


def check(values, baseline, groups):
    """Return JSON-ready aggregate thresholds with zero-based model indices.

    values[i] has shape (m_i, d) and must include baseline[i]. No particular
    alternative order is assumed. groups[i] identifies the prompt of row i.
    For each positive release gap a-b, weak is minimum cost for b>=a, strict
    for b>a, and tie for b==a. None means impossible. The four independent
    perturbations cost one per unlocked row, deleted row, replacement, or
    unlocked prompt. Deletion leaves at least one row. Replacement leaves
    n observations with each original row copied zero, one or two times.
    """
    release = [tuple(r) for r in baseline]
    n = len(release)
    if not n or len(release[0]) < 2 or len(values) != n or len(groups) != n:
        raise ValueError("need aligned nonempty inputs with at least two models")
    d = len(release[0])
    release = [_vector(r, d) for r in release]
    options, by_prompt = [], {}
    for i, (rows, original, key) in enumerate(zip(values, release, groups, strict=True)):
        legal = {_vector(row, d) for row in rows}
        if original not in legal:
            raise ValueError("released vector absent from legal options")
        options.append(legal)
        if key != key:
            raise ValueError("invalid prompt identity")
        by_prompt.setdefault(key, []).append(i)
    totals = [sum(column) for column in zip(*release, strict=True)]
    pairs = []
    for a in range(d):
        for b in range(d):
            gap = totals[a] - totals[b]
            if gap <= 0:
                continue
            margins = [v[a] - v[b] for v in release]
            changes = [{m - v[a] + v[b] for v in legal}
                       for m, legal in zip(margins, options, strict=True)]
            rematch = _cost(gap, changes)
            prompt = (rematch.copy() if len(by_prompt) == n else
                      _cost(gap, [_joint(changes, ix) for ix in by_prompt.values()]))
            pairs.append(dict(a=a, b=b, gap=gap, rematch=rematch,
                              delete=_cost(gap, [(m,) for m in margins], n-1),
                              replace=_cost(gap, margins, paired=True), prompt=prompt))
    return dict(rows=n, models=d, prompts=len(by_prompt), pairs=pairs)
