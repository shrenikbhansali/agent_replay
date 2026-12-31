"""Exact scalar best-of-K *grade* with a callback for queried candidates.

priority is a permutation of slot IDs, earlier wins, shared across judges.
None means integrate the uniform tie break exactly. order is a separate
query permutation, by default priority (or slot order when integrating).
blocks[g] specifies positive chunk sizes summing to the number of slots
of grade g. Only labels are needed to choose a valid schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb, isfinite
from numbers import Rational, Real
from operator import index


def _labels(labels):
    raw = tuple(labels)
    if not raw or any(x not in (0, 1) for x in raw):
        raise ValueError("expected nonempty binary labels")
    return tuple(map(int, raw))


def _permutation(ids, n):
    out = tuple(map(index, ids))
    if len(out) != n or set(out) != set(range(n)):
        raise ValueError("expected a permutation of all slot IDs")
    return out


def _scores(values, n):
    raw = tuple(values)
    if len(raw) != n:
        raise ValueError("one scalar per requested slot required")
    for x in raw:
        if not isinstance(x, Real) or not (isinstance(x, Rational) or isfinite(x)):
            raise ValueError("expected finite real scalar scores")
    return raw


def partition(n, pieces):
    """As equal as possible, smaller chunks first. At most 'pieces' chunks."""
    n, pieces = index(n), index(pieces)
    if n < 0 or pieces < 1:
        raise ValueError("invalid partition size")
    if not n:
        return ()
    pieces = min(pieces, n)
    q, r = divmod(n, pieces)
    return (q,) * (pieces - r) + (q + 1,) * r


def _plan(y, priority, blocks):
    if priority is not None:
        priority = _permutation(priority, len(y))
    sizes = (y.count(0), y.count(1))
    if blocks is None:
        blocks = tuple((1,) * size for size in sizes)
    else:
        blocks = tuple(tuple(map(index, b)) for b in blocks)
        if (tuple(map(sum, blocks)) != sizes or
                any(c < 1 for b in blocks for c in b)):
            raise ValueError("need one partition per grade in 0, 1 order")
    return priority, blocks


@dataclass(frozen=True)
class Result:
    labels: tuple
    priority: tuple | None
    grade: Fraction
    batches: tuple
    mixed_top: tuple

    @property
    def calls(self):
        return sum(map(len, self.batches))

    @property
    def rounds(self):
        return len(self.batches)


class GradeQuery:
    """State for one judge and row, suitable for batching across rows.

    Call next_batch() for slot IDs, observe(scores) in the requested order,
    then repeat until next_batch() is empty. result() is then exact. interval()
    can also be used midway through evaluation to certify an outer winner.
    """

    def __init__(self, labels, *, priority=None, order=None, blocks=None):
        self.labels = y = _labels(labels)
        self.priority, self._blocks = _plan(y, priority, blocks)
        if order is None:
            order = self.priority if self.priority is not None else range(len(y))
        order = _permutation(order, len(y))
        self._groups = [tuple(i for i in order if y[i] == g) for g in (0, 1)]
        self._rank = {} if self.priority is None else {
            i: t for t, i in enumerate(self.priority)}
        self._cursor = [0, 0]
        self._pieces = [0, 0]
        self._batches = []
        self._key = None
        self._top = []

    def _available(self, g):
        return self._cursor[g] < len(self._groups[g])

    def interval(self):
        """Sharp endpoints over all unrestricted completions of unseen scores."""
        candidates = [Fraction(g) for g in (0, 1) if self._available(g)]
        if self._top:
            candidates.append(Fraction(sum(self.labels[i] for i in self._top),
                                       len(self._top)))
        return min(candidates), max(candidates)

    def next_batch(self):
        low, high = self.interval()
        if low == high:
            return ()
        if not self._top:
            active = (0, 1)
        else:
            # A mixed seen tie has no decisive witness. Either side can
            # advance. Never wait on an already exhausted group.
            g = 1 - self.labels[self._top[0]]
            active = (g if self._available(g) else 1-g,)
        batch = []
        for g in active:
            i = self._cursor[g]
            size = self._blocks[g][self._pieces[g]]
            batch.extend(self._groups[g][i:i+size])
        return tuple(batch)

    def observe(self, values):
        batch = self.next_batch()
        if not batch:
            raise RuntimeError("grade is already certified")
        scores = _scores(values, len(batch))
        for i, score in zip(batch, scores):
            key = (score, -self._rank.get(i, 0))
            if self._key is None or key > self._key:
                self._key, self._top = key, [i]
            elif key == self._key:
                self._top.append(i)
            self._cursor[self.labels[i]] += 1
        for g in {self.labels[i] for i in batch}:
            self._pieces[g] += 1
        self._batches.append(batch)

    def result(self):
        low, high = self.interval()
        if low != high:
            raise RuntimeError("unresolved grade")
        # Only mixed top ties require the identities for joint disagreement.
        mixed = tuple(sorted(self._top)) if 0 < low < 1 else ()
        return Result(self.labels, self.priority, low, tuple(self._batches), mixed)


def evaluate(labels, score_batch, *, priority=None, order=None, blocks=None):
    """Call score_batch(tuple_of_slot_ids) only for needed scalar scores."""
    q = GradeQuery(labels, priority=priority, order=order, blocks=blocks)
    while True:
        ids = q.next_batch()
        if not ids:
            return q.result()
        q.observe(score_batch(ids))


def disagreement(a, b):
    """Two-sided grade disagreement using one common tie order per row.

    In the integrated mode, take the exact expectation over all common orders.
    Both judges must refer to the same candidate identities in the same slots.
    """
    if a.labels != b.labels or a.priority != b.priority:
        raise ValueError("need common labels and tie convention")
    if not a.mixed_top or not b.mixed_top:
        return abs(a.grade - b.grade)
    left, right = set(a.mixed_top), set(b.mixed_top)
    s = sum((abs(a.labels[i] - b.grade) for i in left - right), Fraction())
    s += sum((abs(a.labels[i] - a.grade) for i in right - left), Fraction())
    return s / len(left | right)


def possible_winners(intervals):
    """Exact remaining leaderboard winners for independent attainable endpoints.

    Pass one pair (lower, upper) per model for its total. Earlier wins ties.
    """
    vals = tuple(intervals)
    if not vals or any(not lo <= hi for lo, hi in vals):
        raise ValueError("invalid intervals")
    target = max((lo, -i) for i, (lo, _) in enumerate(vals))
    return tuple(i for i, (_, hi) in enumerate(vals) if (hi, -i) >= target)


def _tail_cost(parts, miss):
    cost = Fraction()
    used = 0
    for c in parts:
        cost += c * miss(used)
        used += c
    return cost


def expected_calls(labels, scores, *, priority=None, blocks=None):
    """Audit from a full list. Average over query orders independent of priorities.

    Scores and tie priority are fixed. This is NOT a scoring policy. The actual
    query order must be randomized separately for this expectation to apply.
    """
    y = _labels(labels)
    values = _scores(scores, len(y))
    priority, blocks = _plan(y, priority, blocks)
    if not all(blocks):
        return Fraction()
    rank = {} if priority is None else {i: t for t, i in enumerate(priority)}
    keys = [[(values[i], -rank.get(i, 0)) for i, label in enumerate(y) if label == g]
            for g in (0, 1)]
    total = Fraction()
    for g in (0, 1):
        n, threshold = len(keys[g]), max(keys[1-g])
        b = sum(x > threshold for x in keys[g])
        total += _tail_cost(blocks[g], lambda k: Fraction(comb(n-b, k), comb(n, k)))
    return total


def exchangeable_calls(labels, scores, *, priority=None, blocks=None):
    """Audit over independent permutations of raw scores within each grade.

    Uses priority as the query order. Accounts for ties and their known
    priorities. The unbatched expectation is a sharp lower bound for the
    stated exchangeable model. Requires the two raw score multisets.
    """
    y = _labels(labels)
    scores = _scores(scores, len(y))
    priority, blocks = _plan(y, priority, blocks)
    if priority is None:
        return expected_calls(y, scores, blocks=blocks)
    if not all(blocks):
        return Fraction()
    by_grade = [[scores[i] for i, label in enumerate(y) if label == g] for g in (0, 1)]
    total = Fraction()
    for g in (0, 1):
        ours, other = by_grade[g], by_grade[1-g]
        n, v = len(ours), len(other)
        threshold = max(other)
        tied = other.count(threshold)
        a = sum(x > threshold for x in ours)
        e = ours.count(threshold)
        # j denotes the position of the earliest of 'tied' top scores
        # within the opposite grade. h of our slots precede this position.
        h = j = 0
        for i in priority:
            if y[i] == g:
                h += 1
                continue
            j += 1
            ways = comb(v-j, tied-1)
            if not ways:
                break

            def miss(k):
                if k > n-a:
                    return Fraction()
                r = min(k, h)
                return (Fraction(comb(n-a, k), comb(n, k)) *
                        Fraction(comb(n-a-e, r), comb(n-a, r)))

            total += Fraction(ways, comb(v, tied)) * _tail_cost(blocks[g], miss)
    return total


def savings_fraction(n, pieces):
    """Worst fraction of sequential expected savings retained by partition()."""
    blocks = partition(n, pieces)
    if n < 2:
        return Fraction(1)  # No avoidable calls in a singleton winning grade.
    return Fraction(n*n - sum(c*c for c in blocks), n*(n-1))


def two_round_mix(n0, n1):
    """Return probabilities of probing grade 0/1 and minimax savings fraction.

    Probe by splitting the chosen class in two via partition(n, 2), exhaust
    the other in round one. Randomize query order independently of priorities.
    """
    n0, n1 = index(n0), index(n1)
    if min(n0, n1) < 1:
        raise ValueError("two-round design only needed on mixed labels")
    if n0 == 1:
        return Fraction(), Fraction(1), savings_fraction(n1, 2)
    if n1 == 1:
        return Fraction(1), Fraction(), savings_fraction(n0, 2)
    a, b = savings_fraction(n0, 2), savings_fraction(n1, 2)
    return b/(a+b), a/(a+b), a*b/(a+b)
