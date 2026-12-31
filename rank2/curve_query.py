"""Certificates for mean winning grade over every uniform k-subset.

One call reveals one text's scalar score. The default is one slot per text.
Optional copies repeat the atom with its grade and score. All fraction-valued
calculations integrate uniform tie priorities. See curve_query.md.
"""

from bisect import bisect_left
from fractions import Fraction
from itertools import accumulate, groupby
from math import comb
from operator import index

from rank2.exact_grade import _labels, _permutation, _scores


def _budgets(ks, t):
    if ks is None:
        return tuple(range(1, t+1))
    try:
        ks = (index(ks),)
    except TypeError:
        ks = tuple(sorted(set(map(index, ks))))
    if not ks or min(ks) < 1 or max(ks) > t:
        raise ValueError("need at least one budget in 1..T")
    return ks


def _blocks(labels, copies, seen):
    """Descending score blocks as (size, passes), without imputations."""
    for _, group in groupby(sorted(seen, key=seen.get, reverse=True), key=seen.get):
        items = list(group)
        yield (sum(copies[i] for i in items),
               sum(copies[i] for i in items if labels[i]))


def _mean(t, k, blocks):
    # A block matters when the sample avoids all higher blocks and hits it.
    left, num = t, Fraction()
    for size, passes in blocks:
        if passes:
            num += Fraction(passes, size) * (comb(left, k)-comb(left-size, k))
        left -= size
    return num / comb(t, k)


class CurveQuery:
    """Incremental evaluator. The only observed target scores enter via observe.

    ks is one budget, an iterable, or None for the entire curve. error bounds
    absolute error at every requested budget. Default order is by descending
    multiplicity then text ID within each grade. Randomize order externally
    for the uniform-order cost law on distinct slots.
    """

    def __init__(self, labels, ks=None, *, error=0, order=None, copies=None):
        self.labels = y = _labels(labels)
        n = len(y)
        self.copies = m = (1,)*n if copies is None else tuple(map(index, copies))
        if len(m) != n or min(m) <= 0:
            raise ValueError("one positive integer per text required")
        self.t = sum(m)
        self.ks = _budgets(ks, self.t)
        self.error = Fraction(error)
        if self.error < 0:
            raise ValueError("negative tolerance")
        ids = (sorted(range(n), key=lambda i: -m[i]) if order is None
               else _permutation(order, n))
        self._pending = [[i for i in reversed(ids) if y[i] == g] for g in (0, 1)]
        self._seen = {}
        self._planned_zero = None
        if self.ks[-1] == 2 and self.error:
            # A known cross pair removes one unit of width before division
            # by C(T,2). Maximize known cross pairs per call within each grade.
            a, b = (list(accumulate([0] + [m[i] for i in reversed(q)]))
                    for q in self._pending)
            target = a[-1]*b[-1] - 2*self.error*comb(self.t, 2)
            if target > 0:
                _, self._planned_zero = min(
                    (i + bisect_left(b, target/w), i) for i, w in enumerate(a)
                    if w*b[-1] >= target)


    @property
    def queried(self):
        return tuple(self._seen)

    def intervals(self):
        neg, pos = (sum(self.copies[i] for i in ids) for ids in self._pending)
        known = list(_blocks(self.labels, self.copies, self._seen))
        low = [(neg, 0)] + known + [(pos, pos)]
        high = [(pos, pos)] + known + [(neg, 0)]
        return {k: (_mean(self.t, k, low), _mean(self.t, k, high))
                for k in self.ks}

    def next_id(self):
        if all(hi-lo <= 2*self.error for lo, hi in self.intervals().values()):
            return None
        # Query opposite the current leader while possible. At a mixed top
        # tie either side is legal. After one side runs out, take the other.
        active = (1-self.labels[max(self._seen, key=self._seen.get)]
                  if self._seen else 0)
        if self._planned_zero is not None:
            active = int(sum(self.labels[i] == 0 for i in self._seen)
                         >= self._planned_zero)
        if not self._pending[active]:
            active = 1-active
        return self._pending[active][-1]

    def observe(self, score):
        i = self.next_id()
        if i is None:
            raise ValueError("already certified")
        self._seen[i] = _scores((score,), 1)[0]
        self._pending[self.labels[i]].pop()

    def estimates(self):
        """Current minimax midpoints. Check next_id() is None for tolerance."""
        return {k: (lo+hi)/2 for k, (lo, hi) in self.intervals().items()}

    def completion(self):
        """One compatible score per atom, for exact paired analysis."""
        return tuple(self._seen.get(i, 0) for i in range(len(self.labels)))


def evaluate(labels, score, ks=None, **kwargs):
    """Call score(i) only on queried IDs. Return the stopped CurveQuery."""
    state = CurveQuery(labels, ks, **kwargs)
    i = state.next_id()
    while i is not None:
        state.observe(score(i))
        i = state.next_id()
    return state


def expected_calls(labels, scores, ks=None):
    """Offline exact cost under random order within grade, one slot per text."""
    labels = _labels(labels)
    t = len(labels)
    scores = _scores(scores, t)
    ks = [k for k in _budgets(ks, t) if k > 1]
    if not ks or len(set(labels)) == 1:
        return Fraction()
    h = t-min(ks)+1
    sides = [[s for s, y in zip(scores, labels) if y == g] for g in (0, 1)]
    win, lose = sorted(sides, key=max, reverse=True)
    threshold = max(lose)
    b = sum(s > threshold for s in win)
    if b < h:
        return Fraction(t)
    return len(lose) + Fraction(h*(len(win)+1), b+1)


def witness_bound(t, k, error):
    """Sufficient strict leaders for midpoint error at all sizes k..T, k>=2."""
    t, k, error = index(t), index(k), Fraction(error)
    if not 2 <= k <= t or error < 0:
        raise ValueError("expected 2 <= k <= t and a nonnegative tolerance")
    return next(s for s in range(t+1) if comb(t-s, k) <= 2*error*comb(t, k))


def _triangle(strict, early, late, k):
    """Count common subsets weighted by a priority triangle. See the note."""
    value = Fraction()
    for r in range(max(0, k-2-strict), min(k-2, early+late)+1):
        ways = comb(strict, k-2-r) * (comb(early+late+1, r+1)-comb(early, r+1))
        value += Fraction(ways, (late+1)*(r+2))
    return value


def disagreement(labels, left, right, k):
    """Two judges on the same k-subset and same uniform random priority.

    Inputs per *slot*. If both means were certified exactly at k, arbitrary
    completions suffice. Expand repeated atoms first when using copies.
    """
    y = _labels(labels)
    t = len(y)
    k = _budgets(index(k), t)[0]
    a, b = _scores(left, t), _scores(right, t)
    if k == 1:
        return Fraction()
    num = Fraction()
    for i in range(t):
        for j in range(t):
            if y[i] == y[j] or a[j] > a[i] or b[i] > b[j]:
                continue
            strict = only_a = only_b = both = 0
            for z in range(t):
                if z == i or z == j or a[z] > a[i] or b[z] > b[j]:
                    continue
                if a[z] == a[i] and b[z] == b[j]:
                    both += 1
                elif a[z] == a[i]:
                    only_a += 1
                elif b[z] == b[j]:
                    only_b += 1
                else:
                    strict += 1
            if b[i] < b[j]:  # priority i before j allowed
                num += _triangle(strict, only_a, only_b+both, k)
            if a[j] < a[i]:  # priority j before i allowed
                num += _triangle(strict, only_b, only_a+both, k)
    return num/comb(t, k)


def two_round_plan(sizes, h):
    """Distribution over (probed grade, prefix length), other grade exhausted.

    Return {} if no saving is possible. Optimal for worst ratio to sequential
    savings with fixed prefix order on distinct slots. See curve_query.md.
    """
    a, b = map(index, sizes)
    h = index(h)
    if min(a, b, h) < 1:
        raise ValueError("expected positive mixed counts and threshold")
    weights = {(g, m): Fraction(1, n-m) for g, n in enumerate((a, b))
               for m in range(h, n)}
    total = sum(weights.values())
    return {k: w/total for k, w in weights.items()}


def cutoffs(size, h, retain=Fraction(1, 2)):
    """Shortest fixed list of chunk ends guaranteeing pathwise retention.

    The last end is size, including when no saving can ever be realized.
    """
    size, h, retain = index(size), index(h), Fraction(retain)
    if min(size, h) < 1 or not 0 < retain <= 1:
        raise ValueError("need positive size, h and a fraction in (0,1]")
    ends, saved = [size], 1
    while saved <= size-h:
        ends.append(size-saved)
        saved = saved//retain + 1
    return tuple(reversed(ends))
