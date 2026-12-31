"""Exact certificates for the missing K=5 in Abdaljalil et al., Table 8.

Only the public display intervals in practice2.json are read. All arithmetic
up to the final display uses quality points (0 to 100) and rational numbers.
"""
from fractions import Fraction as Q
from functools import lru_cache
from json import loads
from math import comb, lcm
from pathlib import Path

T = 256
K = 5
BUDGETS = (2, 4, 8, 16, 32, 64, 128, 256, 1)
# Coefficients in millionths. The last entry multiplies the common F1.
OTHER = (-94728, 750185, 446976, -176489, 91374, -44650, 16801, -3846, 16495)
COUNTS = (-92844, 742444, 463959, -206482, 140241, -117383, 150482, -94795, 16495)
STRICT = (117390, -783022, -421900, 159682, -80547, 38702, -14422, 3284, -16495)


def top_support(residual, levels):
    """Maximize the linear form on [0,1] words with <= levels runs.

    Result at index w-1 requires at least w constant entries at the start.
    Thresholding the word suffices, so the dynamic program uses binary words.
    """
    t = len(residual)
    if not (t >= 1 and 1 <= levels <= t):
        raise ValueError("invalid dimensions")
    scale = lcm(*(x.denominator for x in residual))
    r = [int(x*scale) for x in residual]
    prefix = sum(r)
    result = [None] * t
    tail = [(0, 0)] * levels
    for i in reversed(range(t)):
        prefix -= r[i]
        # tail[j][b] starts with b and allows j later bit changes.
        curr = [(tail[0][0], r[i] + tail[0][1])]
        for j in range(1, levels):
            curr.append((max(tail[j][0], tail[j-1][1]),
                         r[i] + max(tail[j][1], tail[j-1][0])))
        tail = curr
        result[i] = Q(max(tail[-1][0], prefix + tail[-1][1]), scale)
    return tuple(result)


@lru_cache(None)
def supports(coeff, sign, levels=5):
    def weight(i, k):
        return Q(comb(T-i, k-1), comb(T, k))
    residual = [
        sign*weight(i, K) - sum(Q(a, 10**6)*weight(i, k)
                                 for a, k in zip(coeff, BUDGETS))
        for i in range(1, T+1)
    ]
    return tuple(100*v for v in top_support(residual, levels))


def display():
    spec = loads(Path(__file__).with_name("practice2.json").read_text())
    if spec["t"] != T:
        raise ValueError("unexpected pool size")
    rows = {}
    for name, cells in spec["models"].items():
        vals = []
        for k in BUDGETS[:-1]:
            pair = cells[str(k)]
            if not all(x.endswith("%") for x in pair):
                raise ValueError("expected quality points encoded as percents")
            lo, hi = (Q(x[:-1]) for x in pair)
            if hi-lo != Q(2, 100):
                raise ValueError("expected intervals of radius 0.01")
            vals.append((lo+hi)/2)
        rows[name] = vals
    return rows


def margins(rows):
    """Return lower bounds for Strict minus the competing rubric."""
    def base(name, a=OTHER, radius=Q(1, 100)):
        if a[-1] + STRICT[-1] != 0:
            raise ValueError("singleton terms must cancel")
        return -sum((z*y + abs(z)*radius)/10**6
                    for model, co in [(name, a), ("Strict", STRICT)]
                    for y, z in zip(rows[model], co[:-1]))

    s = supports(STRICT, -1)[0]
    h = supports(OTHER, +1)
    g = supports(COUNTS, +1)
    common = base("Moderate") - s
    # If the mean top width is at least 0.496 T, this affine majorant
    # bounds the mean of h without knowing any individual widths.
    penalty = Q(8, 10000)
    pooled = max(x + penalty*w for w, x in enumerate(h, 1)) - penalty*T*Q(496, 1000)
    return {
        "Lenient": base("Lenient") - s - h[0],
        "Moderate, median": common - (h[0]+h[124])/2,
        "Moderate, pooled": common - pooled,
        "Moderate, counts and median": base("Moderate", COUNTS) - s
                                         - (g[3]+9*g[15]+10*g[125])/20,
        "Moderate, no frequency, nearest": base("Moderate", radius=Q(1, 200))
                                             - s - h[0],
        "Moderate, no frequency, full unit": common - h[0],
    }


if __name__ == "__main__":
    for name, gap in margins(display()).items():
        # Floor, including for negative bounds.
        n = gap * 10**6 // 1
        print(f"Strict minus {name:36} >= {n/10**6:.6f} quality points")
