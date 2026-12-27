"""Optimal fixed-offset discrepancies with checkable interval certificates.

All equalities favor the hypothetical corrector. For additive scores stored in
integer units, endpoints below 2**53 are exact, including the two infinities.
"""

from heapq import heappop, heappush
import numpy as np


def requirements(x, y, objective, eps=0.0):
    """id -> all allowable offsets. Orientation must be consistent within a group."""
    assert eps >= 0
    x, y = map(np.asarray, (x, y))
    assert x.shape == y.shape and x.ndim == 1 and np.isfinite(x).all() and np.isfinite(y).all()
    if objective == "symmetric":
        l, r = np.minimum(x, -y), np.maximum(x, -y)
    elif objective == "target":
        l = np.where(y < -eps, x, -np.inf)
        r = np.where(y > eps, x, np.inf)
    else:
        raise ValueError(objective)
    return l - eps, r + eps


def contains(l, r, p):
    return (l <= p) & (p <= r)


def partition(l, r):
    """A minimum cover by chains of strictly disjoint closed intervals."""
    assert l.shape == r.shape and l.ndim == 1 and (l <= r).all()
    chains = []
    heap = []
    for j in np.lexsort((np.arange(len(l)), r, l)):
        if heap and heap[0][0] < l[j]:
            _, k = heappop(heap)
        else:
            k = len(chains)
            chains.append([])
        chains[k].append(int(j))
        heappush(heap, (r[j], k))
    return chains


def deepest(l, r, guard=False):
    """Independent count of the intervals covered by the best finite point."""
    assert l.shape == r.shape and (l <= r).all()
    pts = np.concatenate((np.array([0.0]), l[np.isfinite(l)], r[np.isfinite(r)]))
    if guard:
        ok = contains(l, r, 0)
        if ok.any():
            pts = pts[contains(l[ok].max(), r[ok].min(), pts)]
    enter = np.searchsorted(np.sort(l), pts, side="right")
    leave = np.searchsorted(np.sort(r), pts, side="left")
    j = int((enter - leave).argmax())
    return float(pts[j])


def certify(l, r):
    """Partition and point are dual witnesses. Neither needs an optimizer to check."""
    assert not np.isnan(l).any() and not np.isnan(r).any()
    assert not np.isposinf(l).any() and not np.isneginf(r).any()
    chains = partition(l, r)
    point = deepest(l, r)
    preserve = deepest(l, r, True)
    coverage = contains(l, r, point)
    keeps = contains(l, r, preserve)
    original = contains(l, r, 0)
    assert sorted(j for a in chains for j in a) == list(range(len(l)))
    for chain in chains:
        assert all(r[i] < l[j] for i, j in zip(chain, chain[1:]))
    assert len(chains) == coverage.sum()
    assert keeps[original].all()
    assert original.sum() <= keeps.sum() <= coverage.sum()
    return dict(
        n=len(l),
        before=int((~original).sum()),
        minimum=len(l) - len(chains),
        protected=int((~keeps).sum()),
    ), (point, preserve, chains)


def scaled(l, r, vector):
    """Offset must equal a common scalar times vector. Return impossible zero entries."""
    u = np.asarray(vector, float)
    assert u.shape == l.shape == r.shape and np.isfinite(u).all()
    use = u != 0
    impossible = (~use) & (~contains(l, r, 0))
    left = np.full(u.shape, -np.inf)
    right = np.full(u.shape, np.inf)
    a = l[use] / u[use]
    b = r[use] / u[use]
    left[use] = np.minimum(a, b)
    right[use] = np.maximum(a, b)
    ok = ~impossible
    return left[ok], right[ok], np.flatnonzero(impossible)


def grouped(l, r, code):
    code = np.asarray(code, int)
    assert l.shape == r.shape == code.shape
    assert (code >= 0).all()
    keys = np.unique(code)
    by_key = {}
    totals = dict(n=0, before=0, minimum=0, protected=0)
    hist = {}
    order = np.argsort(code, kind="stable")
    ends = np.searchsorted(code[order], keys, side="right")
    start = 0
    for k, end in zip(keys, ends, strict=True):
        ids = order[start:end]
        start = end
        z, cert = certify(l[ids], r[ids])
        by_key[int(k)] = cert
        for name, n in z.items():
            totals[name] += n
        for row in cert[2]:
            name = str(len(row))
            hist[name] = hist.get(name, 0) + 1
    assert totals["n"] == len(l)
    assert totals["minimum"] == sum((int(k) - 1) * n for k, n in hist.items())
    return dict(**totals, groups=len(keys), families=hist), by_key
