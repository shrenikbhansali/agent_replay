"""Sharp deployment bounds given all balanced matching leaderboard totals.

Each input row is a sequence of m ones and m zeroes in descending order of
a *strict* scalar score. A one denotes a passing answer. Different rows may
have different latent orders. See theory.md for observables and assumptions.
All bounds and witnesses use exact integers. Only the optional large-DP
accelerator needs NumPy.
"""

from math import comb
from operator import index


def _panel(rows):
    panel = []
    size = None
    for row in rows:
        raw = tuple(row)
        if size is None:
            size = len(raw)
        if (len(raw) != size or not size or any(x not in (0, 1) for x in raw)
                or 2 * sum(map(int, raw)) != size):
            raise ValueError("need equally long rows with m>0 ones and m zeroes")
        panel.append(tuple(map(int, raw)))
    if not panel:
        raise ValueError("need a nonempty panel")
    return panel, size // 2


def _match_extrema(row):
    # Two independent greedy matchings. Give each pass a stronger failure if
    # possible for the minimum. Give each failure a stronger pass for the max.
    lo = hi = waiting_fail = waiting_pass = 0
    for grade in row:
        if grade:
            waiting_pass += 1
            if waiting_fail:
                waiting_fail -= 1
            else:
                lo += 1
        else:
            waiting_fail += 1
            if waiting_pass:
                waiting_pass -= 1
                hi += 1
    return lo, hi


def bounds(rows):
    """Integer counts. 'local' observes all totals per row, 'pooled' only sums.

    match_min/max count won pairs (out of m*rows). actual, pooled_min/max,
    and local_min/max count full-list successes (out of rows).
    """
    panel, m = _panel(rows)
    extrema = [_match_extrema(row) for row in panel]
    a, b = (sum(values) for values in zip(*extrema))
    r = len(panel)
    return dict(rows=r, m=m, match_min=a, match_max=b,
                pooled_min=max(0, b - (m - 1) * r), pooled_max=min(r, a),
                local_min=sum(hi == m for _, hi in extrema),
                local_max=sum(lo > 0 for lo, _ in extrema),
                actual=sum(row[0] for row in panel))


def _cuts(row):
    """Yield (length of prefix to move to end, shift in wins, new top)."""
    shift = 0
    for i, bit in enumerate(row):
        yield i, shift, bit
        shift += 1 - 2 * bit


def witness(rows, desired, pooled=True):
    """Return one cut length per row giving the requested count or top grades.

    Apply cuts to the original *labeled* rank lists. The same prefix rotation
    preserves every file total, including files with the same pairing repeated
    in both orientations. With pooled=False preserve each row total as well.
    """
    panel, m = _panel(rows)
    intervals = []
    for row in panel:
        lo, hi = _match_extrema(row)
        intervals.append((-lo, m - hi))
    try:
        count = index(desired)
    except TypeError:
        grades = tuple(desired)
        if len(grades) != len(panel) or any(x not in (0, 1) for x in grades):
            raise ValueError("need one binary target per row")
        grades = list(map(int, grades))
    else:
        if count < 0 or count > len(panel):
            raise ValueError("target out of range")
        if pooled:
            grades = [int(i < count) for i in range(len(panel))]
        else:
            grades = [int(h == 0) for _, h in intervals]
            extra = count - sum(grades)
            for i, (l, h) in enumerate(intervals):
                if extra > 0 and l < 0 < h:
                    grades[i] = 1
                    extra -= 1
            if extra:
                raise ValueError("target outside the local interval")
    extra = -sum(l + grade for (l, _), grade in zip(intervals, grades))
    cuts = []
    for row, (l, h), grade in zip(panel, intervals, grades):
        low, high = l + grade, h + grade - 1
        if pooled:
            add = min(high - low, extra)
            shift = low + add
            extra -= add
        else:
            shift = 0
        if not low <= shift <= high:
            raise ValueError("incompatible target")
        cuts.append(next(i for i, d, g in _cuts(row) if (d, g) == (shift, grade)))
    if pooled and extra:
        raise ValueError("target outside the pooled interval")
    return cuts


def _options(row, weights):
    """Each possible shift maps to min/max count of successful k-subsets."""
    options = {}
    extended = row + row
    for i, d, _ in _cuts(row):
        val = sum(w for j, w in enumerate(weights) if extended[i + j])
        low, high = options.get(d, (val, val))
        options[d] = min(val, low), max(val, high)
    return options


def _combine(tables, limit, vector):
    # Reachable shifts form an integer interval. Discard prefixes whose
    # accumulated shift cannot be canceled by the remaining rows.
    if vector:
        import numpy as np
        low = np.zeros(1, dtype=np.int64)
        high = low.copy()
    else:
        low, high = [0], [0]
    suffix_min = sum(map(min, tables))
    suffix_max = sum(map(max, tables))
    start = end = 0
    for opts in tables:
        suffix_min -= min(opts)
        suffix_max -= max(opts)
        first = max(start + min(opts), -suffix_max)
        last = min(end + max(opts), -suffix_min)
        n = last - first + 1
        if vector:
            lower = np.full(n, limit, dtype=np.int64)
            upper = np.zeros(n, dtype=np.int64)
        else:
            lower, upper = [limit] * n, [0] * n
        for shift, (small, large) in opts.items():
            left = max(start + shift, first)
            right = min(end + shift, last)
            if left > right:
                continue
            a = left - start - shift
            b = left - first
            width = right - left + 1
            if vector:
                s = slice(a, a + width)
                t = slice(b, b + width)
                np.minimum(lower[t], low[s] + small, out=lower[t])
                np.maximum(upper[t], high[s] + large, out=upper[t])
            else:
                for j in range(width):
                    lower[b+j] = min(lower[b+j], low[a+j] + small)
                    upper[b+j] = max(upper[b+j], high[a+j] + large)
        low, high = lower, upper
        start, end = first, last
    return int(low[0]), int(high[0])


def curve_bounds(rows, k, pooled=True):
    """Sharp endpoints at one k, conditional on all indexed matching totals.

    Returns min, max and actual numerators over denominator rows*C(2m,k).
    These are accuracies for a uniform k-subset without replacement. Endpoints
    for different k need not be attainable by a single latent order.
    """
    panel, m = _panel(rows)
    k = index(k)
    if not 1 <= k <= 2 * m:
        raise ValueError("k must lie between 1 and 2m")
    denominator = len(panel) * comb(2*m, k)
    weights = [comb(2*m - 1 - i, k - 1) for i in range(2*m - k + 1)]
    actual = sum(w * y for row in panel for y, w in zip(row, weights))
    if k <= 2:
        lo = hi = actual
    elif k == 2*m:
        b = bounds(panel)
        key = "pooled" if pooled else "local"
        lo, hi = b[key + "_min"], b[key + "_max"]
    else:
        tables = [_options(row, weights) for row in panel]
        if pooled:
            vector = len(panel) >= 32 and denominator < 2**63
            if vector:
                try:
                    import numpy  # noqa: F401
                except ImportError:
                    vector = False
            lo, hi = _combine(tables, denominator, vector)
        else:
            lo, hi = (sum(v) for v in zip(*(opts[0] for opts in tables)))
    return dict(min=lo, max=hi, actual=actual, denominator=denominator)
