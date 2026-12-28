"""A sufficient condition to realize the binding single-rival upper bound.

Use the ordered vertex construction on all rows except a subset with two
adjacent values in the binding contrast. Their sum can absorb the last
rounding error. Give no credit for favorable draws on other coordinates
of those reserved rows. All eligibility and margin checks are exact.
"""

from score_columns import signed
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
import numpy as np
from question_law import bins, upper
from rounding import guarantee


def merge(rows, groups):
    rows = signed(rows)
    out = []
    for part in bins(rows, groups):
        z = part[0].astype(np.int64)
        for v in part[1:]:
            assert len(z) * len(v) <= 2_000_000
            z = (z[:, None, :] + v[None, :, :]).reshape(-1, z.shape[1])
        out.append(z)
    return out


@dataclass
class Summary:
    mean: list
    widths: list
    losses: list
    share: Q
    cutoff: int


def summarize(x, a, p, priority=None):
    # Entries are contrasts of B against each rival, including rival A.
    assert 0 < p <= 1 and x.dtype == np.int64
    n, d = x.shape
    full, rem = divmod(n * p.numerator, p.denominator)
    at = max(1, full + int(rem > 0))
    y = x[:, a]
    v = int(np.partition(y, n - at)[n - at])
    good = y > v
    tied = y == v
    count = int(good.sum())
    assert count < n * p <= count + int(tied.sum())
    part = x[good]
    if priority is not None:
        # Deterministic fill by contrasts to the weakest remaining rivals.
        equal = x[tied]
        if priority and len(equal) > 1:
            order = np.lexsort(-equal[:, priority[::-1]].T)
            equal = equal[order]
        take = full - count
        total = (part.sum(0) + equal[:take].sum(0)).astype(object) * p.denominator
        if rem:
            total += equal[take].astype(object) * rem
        den = n * p.numerator
        support = np.concatenate((part, equal[: at - count]))
    else:
        many = int(tied.sum())
        den = n * p.numerator * many
        total = part.sum(0).astype(object) * p.denominator * many + x[tied].sum(
            0
        ).astype(object) * (n * p.numerator - count * p.denominator)
        support = x[y >= v]
    lo = list(map(int, support.min(0)))
    wid = list(map(int, support.max(0) - support.min(0)))
    mu = [Q(int(z), den) for z in total]
    loss = [z - t for z, t in zip(mu, lo, strict=True)]
    assert all(0 <= c <= s for c, s in zip(loss, wid, strict=True))
    assert lo[a] == v
    return Summary(mu, wid, loss, loss[a] if wid[a] == 1 else Q(0), v)


def core_check(terms, a, k, aux):
    """Sufficient test for a given set of adjusted rows.

    A model with conditional expected margin k can be made to have exactly
    k in every file if the binary rows can absorb the final variation.
    """
    d = len(terms[0].mean)
    assert len(aux) == len(set(aux)) and all(0 <= i < len(terms) for i in aux)
    idx = set(aux)
    core = [t for i, t in enumerate(terms) if i not in idx]
    fix = [terms[i] for i in aux]
    assert all(t.widths[a] == 1 and 0 < t.share < 1 for t in fix)
    w = max((t.widths[a] for t in core), default=0)
    capacity = sum((min(t.share, 1 - t.share) for t in fix), Q(0))
    assert sum(t.mean[a] for t in terms) == k
    # A is released last, so the other coordinates have ranks 2,...,d.
    mu = [sum((t.mean[j] for t in terms), Q(0)) for j in range(d)]
    tolerance = []
    slack = []
    for j in range(d):
        if j == a:
            continue
        haven = mu[j] - sum((t.losses[j] for t in fix), Q(0))
        widths = sorted([t.widths[j] for t in core], reverse=True)[:d]
        upto = 0
        error = 0
        for r, width in enumerate(widths + [0] * d, 1):
            if r > d:
                break
            error += width
            if haven >= max(k, k - 1 + error):
                upto = r
            else:
                break
        tolerance.append((upto, j))
        slack.append((j, haven, widths))
    order = [a] + [j for _, j in sorted(tolerance)]
    rank = {v: i + 1 for i, v in enumerate(order)}
    bounds = [(j, h - max(k, k - 1 + sum(widths[: rank[j]]))) for j, h, widths in slack]
    clear = all(s >= 0 for j, s in bounds)
    assert clear == all(v >= rank[j] for v, j in tolerance)
    return dict(
        holds=bool(clear and capacity >= w),
        aux=list(aux),
        width=w,
        capacity=str(capacity),
        order=order,
        means=list(map(str, mu)),
        surplus={str(j): str(v) for j, v in bounds},
    )


def select(terms, a, k):
    """Find a short valid set. Failure here says nothing about necessity."""
    w = max(t.widths[a] for t in terms)
    opts = [i for i, t in enumerate(terms) if t.widths[a] == 1]
    c = {i: min(terms[i].share, 1 - terms[i].share) for i in opts}
    rivals = [j for j in range(len(terms[0].mean)) if j != a]
    ranks = sorted(rivals, key=lambda j: sum(t.mean[j] for t in terms))
    weights = [{}, {j: 1 for j in rivals}] + [{j: 1} for j in ranks[:3]]
    current = None
    seen = set()
    for weight in weights:
        aux = []
        left = w
        if left:

            def penalty(i):
                cost = sum(terms[i].losses[j] * value for j, value in weight.items())
                return (cost / c[i], -c[i], i)

            for i in sorted(opts, key=penalty):
                aux.append(i)
                left -= c[i]
                if left <= 0:
                    break
        if tuple(sorted(aux)) in seen:
            continue
        seen.add(tuple(sorted(aux)))
        cert = core_check(terms, a, k, aux)
        if current is None:
            current = cert
        if cert["holds"]:
            return cert
        if left > 0:
            break
    return current


def compute(rows, b, k=1):
    rows = signed(rows)
    m = rows[0].shape[1]
    cols = [j for j in range(m) if j != b]
    g = [row[:, b, None] - row[:, cols] for row in rows]
    caps = [upper([Counter(map(int, x[:, a])) for x in g], k) for a in range(m - 1)]
    p = min(caps)
    rec = dict(
        bound=str(p), rivals=cols, upper=list(map(str, caps)), target=b, margin=k
    )
    if p == 0:
        return dict(rec, status="impossible")
    if p == 1:
        means = [sum(Q(int(x[:, j].sum()), len(x)) for x in g) for j in range(m - 1)]
        widths = np.stack([np.ptp(x, axis=0) for x in g]).T
        z = guarantee(means, widths, k)
        return dict(rec, status="constant" if z["ordered"] else "open", ordinary=z)
    a = caps.index(p)
    terms = [summarize(x, a, p) for x in g]
    mu = [sum(z.mean[j] for z in terms) for j in range(m - 1)]
    assert mu[a] == k
    first = select(terms, a, k)
    priority = sorted([j for j in range(m - 1) if j != a], key=lambda j: mu[j])
    rec.update(binding=a, proportional=first)
    if first["holds"]:
        return dict(rec, status="proportional")
    other = [summarize(x, a, p, priority) for x in g]
    second = select(other, a, k)
    return dict(
        rec,
        status="priority" if second["holds"] else "open",
        priority=priority,
        secondary=second,
    )
