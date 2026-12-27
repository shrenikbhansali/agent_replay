"""Integer bounds on two disjoint matched outcomes from a grouped contingency table.

Each writer reveals an individual histogram of types (here the eight triples).
In addition one knows the cross-tabulation after each writer groups its types.
This implementation needs no optimizer, floating point arithmetic or array packages.
"""

from collections import Counter
from itertools import product
from operator import index

TRIPLES = tuple("".join(x) for x in product("01", repeat=3))
FORWARD = ("110", "110")
REVERSE = ("101", "101")


def block_bounds(row, col, table, i, j, k, ell):
    """Bounds for counts of types (i, j) minus (k, ell) in any finite alphabet.

    row and col map each type to (count, group). table maps each (row group,
    column group) to its exact joint count. Omitted cells are zero.
    """

    def total(records):
        acc = Counter()
        for n, g in records.values():
            n = index(n)
            if n < 0:
                raise ValueError("Negative marginal.")
            acc[g] += n
        return acc

    if i == k or j == ell:
        raise ValueError("Use different row and column types for the two outcomes.")
    u, v = total(row), total(col)
    a, b = Counter(), Counter()
    for (g, h), n in table.items():
        n = index(n)
        if n < 0 or g not in u or h not in v:
            raise ValueError("Invalid cross-tabulation.")
        a[g] += n
        b[h] += n
    if a != u or b != v:
        raise ValueError("Cross-tabulation does not match the marginals.")

    def limits(x, y):
        n, g = row[x]
        m, h = col[y]
        size = index(table.get((g, h), 0))
        # d is the two target margins minus the union of their groups.
        d = index(n) + index(m) - u[g] - v[h] + size
        return d, min(index(n), index(m), size)

    dp, mp = limits(i, j)
    dr, mr = limits(k, ell)
    share = row[i][1] == row[k][1] or col[j][1] == col[ell][1]
    # Matching t reverse pairs removes t places from the forward union iff
    # there is a shared group. Minimize the remaining forward intersection.
    lo = max(0, dp + mr * share) - mr
    hi = mp - max(0, dr + mp * share)
    assert lo <= hi
    return dict(positive=[max(0, dp), mp], net=[lo, hi])


def from_counts(counts, level):
    """Apply the formula to a six-bit histogram. No cross-count is 'triples'."""
    if level == "joint_solo":
        level = "SS"
    if level == "triples":
        level = "**"
    if len(level) != 2 or any(k not in "SGB*" for k in level):
        raise ValueError(level)

    def groups(k):
        return {x: x["SGB".index(k)] if k != "*" else "*" for x in TRIPLES}

    left, right = map(groups, level)
    row, col, table = Counter(), Counter(), Counter()
    for key, n in counts.items():
        if len(key) != 6 or set(key) - {"0", "1"} or index(n) < 0:
            raise ValueError("Invalid six-bit count.")
        x, y = key[:3], key[3:]
        row[x] += index(n)
        col[y] += index(n)
        table[left[x], right[y]] += index(n)
    return block_bounds(
        {x: (row[x], left[x]) for x in TRIPLES},
        {x: (col[x], right[x]) for x in TRIPLES},
        table,
        *FORWARD,
        *REVERSE,
    )
