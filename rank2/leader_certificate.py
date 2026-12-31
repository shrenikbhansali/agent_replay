"""Exact finite-panel leaderboard certificates for a scalar best-of-K decision.

labels[row][slot], scores[model][row][slot], costs[model][row][slot].
priority[row] is the tie-breaking permutation of slot IDs, earliest first.
Model IDs (0..M-1) break leaderboard ties, lower first. The offline solver
uses the whole array. online() only sees scores returned by its callback.
See leader_certificate.md for the information model and proof.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from heapq import heapify, heappop, heappush
from itertools import accumulate
from math import isfinite
from numbers import Rational, Real
from operator import index

from rank2.exact_grade import GradeQuery


@dataclass(frozen=True)
class Certificate:
    members: tuple          # Exact top set, or one tolerance-optimal model.
    threshold: int          # Full prompt count including known successes.
    pivot: int | None       # At threshold, lower or equal model IDs qualify.
    tolerance: int | None   # None = exact order. Otherwise acceptable count loss.
    queries: tuple          # (model, row, slot) triples.
    cost: int


@dataclass(frozen=True)
class Execution:
    winner: int
    queries: tuple
    intervals: tuple

    @property
    def calls(self):
        return len(self.queries)


def _real(x):
    if not isinstance(x, Real) or not (isinstance(x, Rational) or isfinite(x)):
        raise ValueError("scores must be finite real numbers")
    return x


def _query(key, y, m):
    j, r, i = map(index, key)
    if not (0 <= j < m and 0 <= r < len(y) and 0 <= i < len(y[r])):
        raise ValueError("invalid query indices")
    return j, r, i


def _panel(labels, priority):
    raw = tuple(tuple(row) for row in labels)
    if not raw or any(not row or any(x not in (0, 1) for x in row) for row in raw):
        raise ValueError("need nonempty binary label lists")
    y = tuple(tuple(map(int, row)) for row in raw)
    if priority is None:
        priority = tuple(tuple(range(len(row))) for row in y)
    else:
        priority = tuple(tuple(map(index, row)) for row in priority)
        if len(priority) != len(y) or any(sorted(p) != list(range(len(row)))
                                          for p, row in zip(priority, y)):
            raise ValueError("one permutation per label list required")
    mixed = tuple(r for r, row in enumerate(y) if not all(row) and any(row))
    base = sum(all(row) for row in y)
    return y, priority, mixed, base


def _prices(y, m, costs):
    if costs is None:
        return (tuple((1,) * len(row) for row in y),) * m
    c = tuple(tuple(tuple(map(index, row)) for row in model) for model in costs)
    if (len(c) != m or any(len(model) != len(y) for model in c) or
            any(len(row) != len(y[r]) or min(row) <= 0
                for model in c for r, row in enumerate(model))):
        raise ValueError("one positive integer cost per query required")
    return c


def _cell(row, order, scores, prices):
    # Strict comparisons, including for a tie between raw scores.
    key = [None] * len(row)
    for rank, i in enumerate(order):
        key[i] = (_real(scores[i]), -rank)
    g = row[max(order, key=key.__getitem__)]
    opponents = tuple(i for i in order if row[i] != g)
    threshold = max(key[i] for i in opponents)
    witness = min((i for i in order if row[i] == g and key[i] > threshold),
                  key=lambda i: (prices[i], i))
    slots = opponents + (witness,)
    return g, sum(prices[i] for i in slots), slots


def _prefix(cells):
    return tuple(accumulate((c for c, _, _ in cells), initial=0))


def _top_choice(success, failure, n, top):
    """Minimize over thresholds (t, -pivot) in O(m*n) after sorting."""
    m = len(success)
    members = frozenset(sorted(range(m), key=lambda j: (-len(success[j]), j))[:top])
    best = None
    for t in range(n+1):
        # Before crossing ID zero at threshold t, members need t+1, and
        # nonmembers need n-t. Sweep one ID at a time, updating one prefix.
        total = missing = 0
        for j in range(m):
            arr, k = (success[j], t+1) if j in members else (failure[j], n-t)
            if k >= len(arr):
                missing += 1
            else:
                total += arr[k]
        for j in range(m):
            if j in members:
                arr, k, new = success[j], t+1, t
            else:
                arr, k, new = failure[j], n-t, n-t+1
            if k >= len(arr):
                missing -= 1
            else:
                total -= arr[k]
            if new >= len(arr):
                missing += 1
            else:
                total += arr[new]
            if j in members and not missing:
                candidate = total, t, j
                if best is None or candidate < best:
                    best = candidate
    cost, t, pivot = best
    take = [(1, t + int(j > pivot)) if j in members else
            (0, n-t + int(j <= pivot)) for j in range(m)]
    return cost, tuple(sorted(members)), t, pivot, take


def _tolerant_choice(success, failure, n, tolerance):
    """A co-leader is allowed even at zero tolerance."""
    best = None
    for t in range(n+1):
        k = max(0, n-t-tolerance)
        total = sum(arr[k] for arr in failure if k < len(arr))
        missing = sum(k >= len(arr) for arr in failure)
        for j, arr in enumerate(success):
            if t >= len(arr) or missing > int(k >= len(failure[j])):
                continue
            candidate = (total + arr[t] - (failure[j][k] if k < len(failure[j]) else 0),
                         j, t)
            if best is None or candidate < best:
                best = candidate
    cost, winner, t = best
    take = [(1, t) if j == winner else (0, max(0, n-t-tolerance))
            for j in range(len(success))]
    return cost, (winner,), t, None, take


def minimum_certificate(labels, scores, *, priority=None, costs=None, top=1,
                        tolerance=None):
    """Find a cheapest hindsight certificate using the complete score array.

    top=k certifies the unordered set of k leaders under deterministic ties.
    tolerance=d instead certifies any one model within d successes of the
    best, with no model priority requirement. These targets differ at d=0.
    """
    y, priority, mixed, base = _panel(labels, priority)
    m, top = len(scores), index(top)
    if not 1 <= top <= m:
        raise ValueError("top must lie between one and model count")
    if tolerance is not None:
        tolerance = index(tolerance)
        if top != 1 or tolerance < 0:
            raise ValueError("tolerance needs top=1 and a nonnegative count")
    prices = _prices(y, m, costs)
    cells = []
    for j, model in enumerate(scores):
        if len(model) != len(y) or any(len(row) != len(y[r]) for r, row in enumerate(model)):
            raise ValueError("score shape disagrees with labels")
        by_grade = ([], [])
        for r in mixed:
            g, cost, slots = _cell(y[r], priority[r], model[r], prices[j][r])
            by_grade[g].append((cost, r, slots))
        for group in by_grade:
            group.sort()
        cells.append(by_grade)
    successes = [_prefix(groups[1]) for groups in cells]
    failures = [_prefix(groups[0]) for groups in cells]
    if tolerance is None:
        choice = _top_choice(successes, failures, len(mixed), top)
    else:
        choice = _tolerant_choice(successes, failures, len(mixed), tolerance)
    cost, members, t, pivot, take = choice
    probes = tuple((j, r, i) for j, (g, k) in enumerate(take)
                   for _, r, slots in cells[j][g][:k] for i in slots)
    return Certificate(members, t + base, pivot, tolerance, probes, cost)


def _intervals(y, priority, mixed, base, m, observed):
    # Independent of the certificate optimizer. Cells omitted entirely are
    # unconstrained on mixed rows. A transcript fixes a cell exactly when
    # every remaining slot has the current top grade.
    low, upper = [base] * m, [base + len(mixed)] * m
    touched = {}
    for key, value in observed.items():
        j, r, i = _query(key, y, m)
        touched.setdefault((j, r), {})[i] = _real(value)
    mixed = set(mixed)
    for (j, r), row in touched.items():
        if r not in mixed:
            continue
        best = max(row.values())
        slot = next(i for i in priority[r] if i in row and row[i] == best)
        g = y[r][slot]
        if all(i in row or grade == g for i, grade in enumerate(y[r])):
            low[j] += g
            upper[j] -= 1-g
    return tuple(zip(low, upper))


def intervals(labels, models, observed, *, priority=None):
    """Sharp total-success endpoints from {(model,row,slot): observed_score}."""
    models = index(models)
    if models < 1:
        raise ValueError("need at least one model")
    return _intervals(*_panel(labels, priority), models, observed)


def certifies(bounds, members, *, tolerance=None):
    """Check the decision against all completions, independently of a pivot."""
    bounds = tuple(bounds)
    ids = tuple(map(index, members))
    selected = set(ids)
    if (not ids or len(selected) != len(ids) or min(ids) < 0 or max(ids) >= len(bounds)
            or any(not lo <= hi for lo, hi in bounds)):
        raise ValueError("invalid endpoints or members")
    if tolerance is not None:
        tolerance = index(tolerance)
        if len(ids) != 1 or tolerance < 0:
            raise ValueError("need one member and nonnegative tolerance")
        return all(hi <= bounds[ids[0]][0] + tolerance
                   for j, (_, hi) in enumerate(bounds) if j not in selected)
    worst = min((bounds[j][0], -j) for j in selected)
    return all((hi, -j) < worst for j, (_, hi) in enumerate(bounds) if j not in selected)


def verify(labels, models, certificate, fetch, *, priority=None, costs=None):
    """Check cost, reported threshold and decision using only the listed scores.

    Verify the requested target separately when consuming a certificate from
    another source. This checks sufficiency. Minimality requires full data.
    """
    m = index(models)
    if m < 1:
        raise ValueError("need at least one model")
    y, priority, mixed, base = _panel(labels, priority)
    prices = _prices(y, m, costs)
    keys = tuple(_query(q, y, m) for q in certificate.queries)
    if (len(set(keys)) != len(keys) or
            sum(prices[j][r][i] for j, r, i in keys) != certificate.cost):
        return False
    observed = {key: fetch(*key) for key in keys}
    bounds = _intervals(y, priority, mixed, base, m, observed)
    members, tol = certificate.members, certificate.tolerance
    if not certifies(bounds, members, tolerance=tol):
        return False
    t, h = index(certificate.threshold), certificate.pivot
    if not base <= t <= base + len(mixed):
        return False
    if tol is not None:
        return (h is None and bounds[members[0]][0] >= t and
                all(hi <= t+tol for j, (_, hi) in enumerate(bounds) if j != members[0]))
    if h not in members:
        return False
    cutoff = t, -h
    return all((lo, -j) >= cutoff if j in members else (hi, -j) < cutoff
               for j, (lo, hi) in enumerate(bounds))


def _resolve(y, priority, j, r):
    q = GradeQuery(y[r], priority=priority[r])
    while True:
        slots = q.next_batch()
        if not slots:
            return int(q.result().grade)
        values = []
        for i in slots:
            values.append((yield j, r, i))
        q.observe(values)


def _robust(y, priority, mixed, base, m):
    n = len(mixed)
    rows = sorted(mixed, key=lambda r: (sum(y[r]), r))
    lo, done = [base] * m, [0] * m
    mix = {(sum(y[r]), len(y[r])-sum(y[r])) for r in mixed}
    if len(mix) == 1 and m > 1:
        passes, failures = next(iter(mix))
        if failures + 1 > (m-1)*(passes + 1):
            # In this regime certification is cheapest on an all-fail
            # panel. Avoid querying the first judge until some rival passes.
            found = False
            for j in range(1, m):
                for r in rows:
                    g = yield from _resolve(y, priority, j, r)
                    done[j] += 1
                    lo[j] += g
                    if g:
                        found = True
                        break
                if found:
                    break
            if not found:
                return 0
    # Select the most optimistic contender. A rival drops out permanently
    # once its upper endpoint trails the true winner.
    heap = [(-(lo[j]+n-done[j]), j) for j in range(m)]
    heapify(heap)
    while True:
        minus_hi, j = heappop(heap)
        if not heap or (-lo[j], j) < heap[0]:
            return j
        g = yield from _resolve(y, priority, j, rows[done[j]])
        lo[j] += g
        done[j] += 1
        heappush(heap, (minus_hi+1-g, j))


def online(labels, models, fetch, *, priority=None, advice=(), share=1):
    """Always recover the exact winner using only fetch(model,row,slot).

    Optional advice is an ordered list of proposed query triples, without
    their scores. Issue up to share advisory calls per fresh robust step.
    The guarantee is for unit cost. advice=() runs the robust rule alone.
    """
    m, share = index(models), index(share)
    if min(m, share) < 1:
        raise ValueError("models and share must be positive integers")
    y, priority, mixed, base = _panel(labels, priority)
    active = set(mixed)
    hints = tuple(dict.fromkeys(key for q in advice
                                if (key := _query(q, y, m))[1] in active))
    observed = {}
    planner = _robust(y, priority, mixed, base, m)
    cursor = 0
    reply = None
    while True:
        try:
            request = planner.send(reply)
        except StopIteration as end:
            winner = end.value
            break
        if request not in observed and cursor < len(hints):
            used = 0
            while used < share and cursor < len(hints):
                key = hints[cursor]
                cursor += 1
                if key not in observed:
                    observed[key] = _real(fetch(*key))
                    used += 1
            if cursor == len(hints):
                bounds = _intervals(y, priority, mixed, base, m, observed)
                leader = max(range(m), key=lambda j: (bounds[j][0], -j))
                if certifies(bounds, (leader,)):
                    return Execution(leader, tuple(observed), bounds)
        if request not in observed:
            observed[request] = _real(fetch(*request))
        reply = observed[request]
    bounds = _intervals(y, priority, mixed, base, m, observed)
    if not certifies(bounds, (winner,)):
        raise AssertionError("online winner lacks certificate")
    return Execution(winner, tuple(observed), bounds)


def ratio_bound(n, models, k, *, passes=None):
    """Proved worst-case unit-call / minimum certificate bound.

    n mixed lists of the same size k. If passes is given, this is the sharp
    deterministic minimax ratio for a common grade composition. With only
    one model or no mixed lists the decision costs zero.
    """
    n, m, k = map(index, (n, models, k))
    if n < 1 or m < 2 or k < 2:
        raise ValueError("need mixed lists and two or more judges")
    bound = min(Fraction(k*n*m, 2*(n+m-2)),
                Fraction(k, 2) + max(2*n, 2*(m-1), Fraction(k, 2)))
    if passes is not None:
        p = index(passes)
        if not 1 <= p < k:
            raise ValueError("invalid pass count")
        s, f = k-p+1, p+1
        if s <= (m-1)*f:
            return max(Fraction(k, s), Fraction(k*n*m, (n-1)*s+(m-1)*f))
        return max(Fraction(k, f), Fraction(k*n*m, s+(n-1)*(m-1)*f))
    return bound
