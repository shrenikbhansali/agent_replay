"""Exact top-grade identified sets from indexed, fixed-margin totals.

Rows are strict score orders of distinct texts. Optional copies are same-grade
identical slots. The default file has P*N edges with all fixed-margin
assignments allowed. See unequal.md for the distinct complete-grid experiment.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from math import gcd
from operator import index


@dataclass(frozen=True)
class Row:
    grades: tuple
    copies: tuple = ()
    length: int = None  # edges in one file, e.g. lcm(P,N) or P*N

    def __post_init__(self):
        g = tuple(map(int, self.grades)) if isinstance(self.grades, str) else tuple(self.grades)
        if not g or not all(y in (0, 1) for y in g):
            raise ValueError("expected a nonempty binary row")
        m = tuple(map(index, self.copies)) or (1,) * len(g)
        if len(m) != len(g) or min(m) <= 0:
            raise ValueError("one positive multiplicity per text required")
        p = sum(c for c, y in zip(m, g) if y)
        n = sum(m) - p
        length = p*n if self.length is None else index(self.length)
        if p*n and (length <= 0 or length % p or length % n):
            raise ValueError("length must be a positive multiple of both counts")
        if not p*n and length:
            raise ValueError("homogeneous rows have no pair calls")
        object.__setattr__(self, "grades", tuple(map(int, g)))
        object.__setattr__(self, "copies", m)
        object.__setattr__(self, "length", length)

    @property
    def steps(self):
        p = sum(c for c, g in zip(self.copies, self.grades) if g)
        n = sum(self.copies) - p
        return (self.length // n, self.length // p) if p*n else (0, 0)


def _row(x):
    return x if isinstance(x, Row) else Row(x)


def _choices(row, trace=False):
    """Yield (offset, top, optional new atom order)."""
    g, m = row.grades, row.copies
    p, n = row.steps
    atoms = tuple(range(len(g)))
    d = 0
    if not p:
        yield 0, g[0], atoms
        return
    if max(m) == 1:
        for i, y in enumerate(g):
            yield d, y, atoms[i:] + atoms[:i] if trace else ()
            d += -n if y else p
        return
    # Start at a grade boundary to join any run crossing the linear cut.
    t = next(i for i, y in enumerate(g) if y != g[i-1])
    d = sum((-n if g[i] else p)*m[i] for i in range(t))
    atoms = atoms[t:] + atoms[:t]
    offset = 0
    for y, group in groupby(atoms, key=g.__getitem__):
        run = tuple(group)
        step = -n if y else p
        weights = {0: ()}
        for i in run:
            for s, subset in tuple(weights.items()):
                weights.setdefault(s+m[i], subset+(i,) if trace else ())
        width = max(weights)
        middle = atoms[offset+len(run):] + atoms[:offset]
        for s, subset in weights.items():
            if s == width:  # next run will cover this boundary
                continue
            order = (tuple(i for i in run if i not in subset) + middle + subset
                     if trace else ())
            yield d + step*s, y, order
        d += step*width
        offset += len(run)


def options(row):
    """Set of (change in every indexed file's count, new top grade)."""
    return {(d, y) for d, y, _ in _choices(_row(row))}


def _add(state, xs):
    low, bits = state
    xs = set(xs)
    if not xs or not bits:
        return 0, 0
    off = min(xs)
    # Avoid a huge zero-filled bitset for sparse rationally weighted panels.
    if isinstance(bits, set):
        return 0, {v+x for v in bits for x in xs}
    span = bits.bit_length() + max(xs)-off
    if span > (1 << 22) and span > 256*len(xs)*bits.bit_count():
        values = set()
        while bits:
            first = bits & -bits
            values.add(low + first.bit_length()-1)
            bits -= first
        return _add((0, values), xs)
    new = 0
    for x in xs:
        new |= bits << (x - off)
    return low+off, new


def _sumsets(groups):
    """Minkowski sum with a bitset or a sparse set."""
    state = (0, 1)
    for xs in groups:
        state = _add(state, xs)
    return state


def _has(support, x):
    low, bits = support
    if isinstance(bits, set):
        return x in bits
    j = x - low
    return 0 <= j < bits.bit_length() and (bits >> j) & 1


def stratum(rows, shift=0):
    """All feasible success counts at a required net offset, common steps.

    Any specified success vector with a returned count can be realized.
    Accepts mixed, distinct-slot rows only. Uses three 1D bitset sums.
    """
    rows = tuple(map(_row, rows))
    shift = index(shift)
    if not rows or any(r.steps != rows[0].steps or not r.length or
                       max(r.copies) != 1 for r in rows):
        raise ValueError("need common steps, mixed grades and distinct slots")
    p, n = rows[0].steps
    div = gcd(p, n)
    if shift % div:
        return ()
    p, n, d = p // div, n // div, shift // div
    all_rows = [options(r) for r in rows]

    def support(target):
        return _sumsets({x // div for x, y in opts if target is None or y == target}
                        for opts in all_rows)

    full = support(None)
    count = len(rows)
    possible = [0] if _has(support(0), d) else []
    possible.extend(t for t in range(1, count)
                    if _has(full, d-n*t) and _has(full, d+p*(count-t)))
    if _has(support(1), d):
        possible.append(count)
    return tuple(possible)


def _scaled(rows, weights):
    weights = ((Fraction(1),) * len(rows) if weights is None
               else tuple(map(Fraction, weights)))
    if len(weights) != len(rows) or any(w <= 0 for w in weights):
        raise ValueError("need one positive rational weight per row")
    base = 1
    for w in weights:
        base = base // gcd(base, w.denominator) * w.denominator
    items = [{(int(base*w)*d, y) for d, y in options(r)} for w, r in zip(weights, rows)]
    div = 0
    for opts in items:
        for d, _ in opts:
            div = gcd(div, d)
    div = div or 1
    return [{(d // div, y) for d, y in opts} for opts in items], [
        Fraction(int(base*w), div) for w in weights]


def _counts(choices):
    stride = len(choices)+1
    state = _sumsets({stride*d+y for d, y in opts} for opts in choices)
    return tuple(t for t in range(stride) if _has(state, t))


def pooled(rows, weights=None):
    """Exact counts for arbitrary small panels. Packed (offset, count) states.

    Weights multiply *raw file counts*, e.g. Fraction(1, r.length) per
    mixed row for macro accuracy. Large common denominators can be costly.
    """
    rows = tuple(map(_row, rows))
    if not rows:
        raise ValueError("empty panel")
    return _counts(_scaled(rows, weights)[0])


def extremes(rows, weights=None):
    """Can all mixed rows simultaneously fail or simultaneously pass?

    Returns two booleans. Requires mixed rows. Uses two 1D bitset sums.
    """
    rows = tuple(map(_row, rows))
    if not rows or any(not r.length for r in rows):
        raise ValueError("need nonempty mixed rows")
    items = _scaled(rows, weights)[0]
    return tuple(bool(_has(_sumsets({d for d, g in opts if g == y}
                                    for opts in items), 0)) for y in (0, 1))


def witness(rows, desired, weights=None):
    """Realize a specified binary vector. Returns new text-index orders."""
    rows = tuple(map(_row, rows))
    desired = tuple(desired)
    if not rows or len(rows) != len(desired) or any(y not in (0, 1) for y in desired):
        raise ValueError("need one target bit per row")
    tables, scale = _scaled(rows, weights)
    suffix = [(0, 1)]
    for opts, y in reversed(list(zip(tables, desired))):
        suffix.append(_add(suffix[-1], {d for d, g in opts if g == y}))
    if not _has(suffix.pop(), 0):
        raise ValueError("incompatible target")
    remaining, orders = 0, []
    for row, y, multiplier in zip(rows, desired, scale):
        tail = suffix.pop()
        for d, g, order in _choices(row, trace=True):
            if y == g and _has(tail, remaining-int(d*multiplier)):
                orders.append(order)
                remaining -= int(d*multiplier)
                break
    return tuple(orders)


def grid_counts(rows):
    """Pooled raw count when every edge is used exactly once. Distinct slots."""
    tables = []
    for row in map(_row, rows):
        if max(row.copies) != 1 or not row.length:
            raise ValueError("need distinct slots and mixed rows")
        p, n = sum(row.grades), row.grades.count(0)
        actual = above = 0
        for y in row.grades:
            above += y
            if not y:
                actual += above
        tables.append({(wins-actual, y) for y in (0, 1)
                       for wins in range(y*n, p*n-(1-y)*p+1)})
    if not tables:
        raise ValueError("empty panel")
    return _counts(tables)
