"""Test one evaluation file using two fresh uniform orders per item.

No model, answer key or external package is required. Each record holds
the three selected ORIGINAL option indices (file, check one, check two).
"""

from argparse import ArgumentParser
from fractions import Fraction as F
from functools import lru_cache
from math import comb
import json
from pathlib import Path


@lru_cache(maxsize=64)
def lower(n, q, den):
    """Largest s with P(Bin(m,q/3)<=s)<=1/den for m=0,...,n.

    Store the integer mass at the last included s and all mass through
    it. As m increases, the threshold either stays or rises by one.
    """
    if q not in (1, 2) or den <= 1 or n < 0:
        raise ValueError
    cut = [-1]
    k = -1
    mass = through = 0
    scale = 1
    r = 3 - q
    for m in range(1, n + 1):
        scale *= 3
        through = 3 * through - q * mass
        nxt = r**m if k == -1 else (q * m * mass) // (k + 1)
        if den * (through + nxt) <= scale:
            through += nxt
            mass = nxt
            k += 1
        elif k >= 0:
            mass = r * m * mass // (m - k)
        assert mass >= 0 and 0 <= through * den <= scale
        cut.append(k)
    return tuple(cut)


def cutoffs(m, models=1):
    if type(models) is not int or models < 1:
        raise ValueError("Number of tested models must be positive.")
    lo = lower(m, 1, 40 * models)
    rev = lower(m, 2, 40 * models)
    return lo, tuple(i - k for i, k in enumerate(rev))


def exact_tail(s, m, q):
    if s > m // 2:
        return 1 - exact_tail(m - s - 1, m, 3 - q)
    num = 0
    mass = (3 - q) ** m
    for k in range(s + 1):
        num += mass
        mass = mass * (m - k) * q // ((k + 1) * (3 - q))
    return F(num, 3**m)


def test(records, models=1):
    n = s = m = 0
    for a, b, c in records:
        if not all(type(x) is int and x >= 0 for x in (a, b, c)):
            raise ValueError("Expected original nonnegative option indices.")
        n += 1
        m += int(len({a, b, c}) == 2)
        s += int(b == c != a)
    if not n:
        raise ValueError("No triples to check.")
    p = min(F(1), 2 * models * min(exact_tail(s, m, 1), exact_tail(m - s, m, 2)))
    lo, hi = cutoffs(m, models)
    if (p <= F(1, 20)) != (s <= lo[m] or s >= hi[m]):
        raise ArithmeticError
    return dict(
        questions=n,
        split=m,
        original_singleton=s,
        models_tested=models,
        reject_at_or_below=lo[m],
        reject_at_or_above=hi[m],
        adjusted_p=float(p),
        flag=p <= F(1, 20),
    )


def selftest():
    for k in (1, 6, 10):
        low, h = cutoffs(100, k)
        for m in range(101):
            terms = [comb(m, s) * 2 ** (m - s) for s in range(m + 1)]
            for s in range(m + 1):
                a = F(sum(terms[: s + 1]), 3**m)
                b = F(sum(terms[s:]), 3**m)
                assert a == exact_tail(s, m, 1) and b == exact_tail(m - s, m, 2)
                assert (40 * k * a <= 1) == (s <= low[m])
                assert (40 * k * b <= 1) == (s >= h[m])
    assert not test([[1, 1, 1], [2, 4, 3]])["flag"]
    assert test([[0, 1, 1]] * 5)["flag"]
    assert test([[0, 0, 1]] * 10)["flag"]
    print(
        "Checked both exact tails and critical values for every split count through 100."
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("triples", type=Path, nargs="?")
    p.add_argument("--models", type=int, default=1)
    a = p.parse_args()
    if a.triples is None:
        selftest()
    else:
        print(json.dumps(test(json.loads(a.triples.read_text()), a.models), indent=2))
