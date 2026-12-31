"""Hard-budget pair screening and unbiased completion on pre-drawn K-slates."""
from dataclasses import dataclass
from math import isfinite
from operator import index

from rank2.exact_grade import GradeQuery


@dataclass(frozen=True)
class Decision:
    winner: int
    values: tuple
    spent: int
    screened: int
    unresolved: int
    completed: int
    extra: int
    contrast_variances: dict  # conditional on the pre-drawn slates, None if unavailable


def _variance(known, observed, errors, h, m, l, n):
    """Unbiased sampling variance of one contrast, including the first phase."""
    r = len(observed)
    v = 0.
    if h > r and r < 2:
        return None
    if m < l:
        if m < 2:
            return None
        def distances(xs):
            return len(xs) * sum(x*x for x in xs) - sum(xs)**2
        pairs = distances(known)
        if h:
            pairs += h / r * (len(known)*sum(x*x for x in observed)
                              + r*sum(x*x for x in known) - 2*sum(observed)*sum(known))
        if h > 1:
            pairs += h*(h-1) / (r*(r-1)) * distances(observed)
        v = (1/m - 1/l) * pairs / (m*(m-1))
    if r < h:
        mean = sum(errors) / r
        v += (h/m)**2 * (1/r - 1/h) * sum((x-mean)**2 for x in errors) / (r-1)
    return (l/n)**2 * max(v, 0.)


def select(labels, judges, budget, screen, read, rng, *, keys=None, predict=None):
    """Each row is a uniformly permuted K-slate. read(row, judge, slot) costs one.

    keys[row][slot] may identify repeated texts with equal scores and grades.
    predict(row, judge, passes, K, pass_score, fail_score) is a frozen rule.
    The default uses the conditional grade under a uniform strict rank prior.
    """
    j, cap, screen = map(index, (judges, budget, screen))
    n = len(labels)
    if not n or j < 2 or cap < 0 or screen < 1:
        raise ValueError('invalid dimensions or budget')
    k = len(labels[0])
    if k < 2 or any(len(y) != k or any(v not in (0, 1) for v in y) for y in labels):
        raise ValueError('expected K binary labels per row')
    pool = [i for i, y in enumerate(labels) if 0 < sum(y) < k]
    l = len(pool)
    m = min(l, screen)
    constant = sum(all(y) for y in labels)
    reserve = cap - 2*m*j
    if m and reserve < j*(k-2):
        raise ValueError('reserve the cost of at least one completion')
    spent = 0
    fixed, pending, guesses = [], [], []
    def start(i, screening):
        nonlocal spent
        y = labels[i]
        positions, multiplicity, loc = [], [], {}
        for t in range(k):
            key = t if keys is None else keys[i][t]
            if key not in loc:
                loc[key] = len(positions)
                positions.append(t)
                multiplicity.append(0)
            z = loc[key]
            if y[positions[z]] != y[t]:
                raise ValueError('repeated text with inconsistent grade')
            multiplicity[z] += 1

        def exact(q, counts=multiplicity):
            result = q.result()
            top = result.mixed_top
            if not top:
                return float(result.grade)
            return sum(counts[z] * result.labels[z] for z in top) / sum(counts[z] for z in top)

        states, mu = [], []
        for a in range(j):
            q = GradeQuery([y[t] for t in positions])
            fail, good = (read(i, a, positions[z]) for z in q.next_batch())
            spent += 2
            q.observe([fail, good])
            states.append(q)
            if not q.next_batch():
                v = exact(q)
            elif predict is None or not screening:
                v = (int(sum(y)) + int(good > fail) - int(good < fail)) / k
            else:
                v = float(predict(i, a, int(sum(y)), k, good, fail))
            if not isfinite(v):
                raise ValueError('invalid prediction')
            mu.append(v)
        return i, positions, states, exact, mu

    def finish(item):
        nonlocal spent
        i, positions, states, exact, mu = item
        for a, q in enumerate(states):
            while q.next_batch() and spent < cap:
                z, = q.next_batch()
                q.observe([read(i, a, positions[z])])
                spent += 1
            if q.next_batch():
                return None
        return [exact(q) for q in states]

    sample = rng.sample(pool, m)
    for i in sample:
        item = start(i, True)
        _, _, states, _, mu = item
        guesses.append(mu)
        if any(q.next_batch() for q in states):
            pending.append(item)
        else:
            fixed.append(mu)

    # An independent random permutation is essential. Do not skip a costly row.
    rng.shuffle(pending)
    observed, errors = [], []
    for item in pending:
        mu = item[-1]
        v = finish(item)
        if v is None:
            break
        observed.append(v)
        errors.append([x - y for x, y in zip(v, mu)])
    h, r = len(pending), len(observed)
    if h and not r:
        raise RuntimeError('no complete residual')
    # All M fit iff their full costs sum to at most cap, an order-invariant
    # event. When this happens, spend the remaining budget on fresh exact rows.
    extra = []
    if r == h and l > m and spent + 2*j <= cap:
        drawn = set(sample)
        tail = [i for i in pool if i not in drawn]
        rng.shuffle(tail)
        for i in tail:
            if spent + 2*j > cap:
                break
            v = finish(start(i, False))
            if v is None:
                break
            extra.append(v)
    t = m + len(extra)
    if r == h:
        fixed = fixed + observed + extra
        observed, errors = [], []
        totals = [sum(v[a] for v in fixed) for a in range(j)]
    else:
        totals = [sum(v[a] for v in guesses) + h/r*sum(e[a] for e in errors)
                  for a in range(j)]
    values = tuple((constant + (l/t if t else 0)*v) / n for v in totals)
    variance = {}
    for a in range(j):
        for b in range(a):
            def contrast(rows):
                return [v[a] - v[b] for v in rows]
            variance[b, a] = (None if (reserve < 2*j*(k-2) and m > 1) or (m == 1 and l > 1) else
                              _variance(contrast(fixed), contrast(observed), contrast(errors),
                                        h if r < h else 0, t, l, n))
    winner = max(rng.sample(range(j), j), key=values.__getitem__)
    return Decision(winner, values, spent, m, h, r, len(extra), variance)
