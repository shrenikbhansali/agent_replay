"""Construct and verify a simultaneous strict majority, or exclude it by a rival.

Every input row is a matrix of binary credits with as many rows as displays.
A file always uses the same display for all competitors. A schedule of n
winning files in T trials is valid if each option o in row i occurs at most
T/|O_i| times. Draw leftover probability independently under residual row laws.
"""

from fractions import Fraction as Q
from hashlib import sha256
from math import lcm

import numpy as np

import binary_limit
from balanced_files import columns


def upper(rows, target, k=1):
    # For one opponent, take as much of each row's large gaps as possible.
    # Integral of surplus on a p-mass event is concave piecewise linear
    # with breakpoints that are multiples of 1/L. Solve against k*p exactly.
    m = rows[0].shape[1]
    L = lcm(*map(len, rows))
    assert L <= 120
    slopes = np.zeros((L, m), np.int64)
    for n in set(map(len, rows)):
        grid = np.stack([r for r in rows if len(r) == n]).astype(np.int64)
        x = grid[:, :, target, None] - grid
        slopes += np.repeat(np.sort(x, axis=1).sum(0)[::-1], L // n, axis=0)
    assert not (np.diff(slopes, axis=0) > 0).any()
    assert not slopes[:, target].any()
    out = {}
    for j in range(m):
        if j == target:
            continue
        pos = 0
        p = Q(1)
        for i, v in enumerate(slopes[:, j]):
            q = int(v) - k
            if pos + q < 0:
                assert q < 0
                p = Q(i, L) + Q(pos, -L * q)
                break
            pos += q
        out[j] = p
    return out


def verify(v, b, ids, T):
    n = ids.shape[1]
    m = v[0].shape[1]
    assert type(T) is int and 0 < n <= T and ids.shape == (len(v), n)
    assert ids.dtype == np.uint8
    score = np.zeros((n, m), np.int64)
    for x, y in zip(v, ids, strict=True):
        assert int(y.max()) < len(x)
        assert int(np.bincount(y).max()) * len(x) <= T
        score += x[y]
    assert not score[:, b].any()
    gaps = np.delete(score, b, axis=1)
    if not (gaps >= 1).all():
        return None
    return dict(
        lower=str(Q(n, T)),
        den=T,
        wins=n,
        worst=gaps.min(0).tolist(),
        digest=sha256(ids.tobytes()).hexdigest(),
    )


def preference(v, rank, T, n):
    counts = []
    rank = np.array(rank, dtype=np.int64)
    for x in v:
        quota = T // len(x)
        assert quota * len(x) == T and 0 < n <= T
        idx = np.argsort(-(x @ rank), kind="stable")
        f = np.empty(len(x), np.int64)
        f[idx] = np.clip(n - quota * np.arange(len(x)), 0, quota)
        counts.append(f)
    return counts


def try_counts(v, b, T, n, mix, top):
    # Mix is a rational mixture of lexicographically resolved row policies.
    # Round quotas to counts rowwise without ever exceeding the legal cap.
    norm = sum(w for w, _ in mix)
    assert 0 < norm < 10**11 and T <= 10**6
    counts = [np.zeros(len(x), np.int64) for x in v]
    for w, rank in mix:
        for f, y in zip(counts, preference(v, rank, T, n), strict=True):
            f += w * y
    for i, f in enumerate(counts):
        y, r = np.divmod(f, norm)
        t = n - int(y.sum())
        if t:
            y[np.argsort(-r, kind="stable")[:t]] += 1
        assert int(y.sum()) == n and int(y.max()) * len(f) <= T
        counts[i] = y
    scores = sum(x.T @ f for x, f in zip(v, counts, strict=True))
    lead = sorted((int(val), j) for j, val in enumerate(scores) if j != b)
    if lead[0][0] < n:
        return None
    for priority in dict.fromkeys([lead[0][1], top, b, lead[-1][1]]):
        ids = columns(v, counts, priority)
        proof = verify(v, b, ids, T)
        if proof is not None:
            proof.update(priority=priority, mix=mix)
            return proof
    return None


def improve(rows, b, p, top, *, sharp=False):
    # p is an upper bound. If the denominator is manageable, seek equality.
    L = lcm(*map(len, rows))
    T = lcm(L, p.denominator)
    n = int(T * p)
    if n > 100000 or T > 10**6 or n * len(rows) > 4_000_000:
        if sharp:
            return None
        n = 0
    pairs = [(T, n)] if n else []
    if not sharp:
        pairs.extend((z * L, z * L // 2 + 1) for z in [1, 3, 15, 81])
    m = rows[0].shape[1]
    v = [r[:, b, None] - r for r in rows]
    G = np.eye(m, dtype=np.int64)
    H = np.ones(m, dtype=np.int64) - G[b]
    active = None
    for T, n in dict.fromkeys(pairs):
        if Q(n, T) > p:
            continue
        for rule in (G[top], H + G[top] * (2 * m + 1), H):
            mix = [[1, rule.tolist()]]
            cert = try_counts(v, b, T, n, mix, top)
            if cert is not None:
                return cert
        if sharp:
            break
        if active is None:
            active = binary_limit.Bound(rows, b)
        sol = active.decide(Q(n, T))
        if sol and active.check(Q(n, T), sol):
            mix = [[w, r[:b] + [0] + r[b:]] for w, r in sol["mix"]]
            cert = try_counts(v, b, T, n, mix, top)
            if cert is not None:
                return cert
    return None


def inspect(rows, results, sharp=True):
    m = rows[0].shape[1]
    out = []
    for b in range(m):
        caps = upper(rows, b)
        p, j = min((bound, j) for j, bound in caps.items())
        summary = dict(
            id=b,
            upper=str(p),
            rival=j,
            all_caps={str(t): str(x) for t, x in caps.items()},
        )
        certified = None
        if b == results["runner"]:
            for rule, coin in results["coin"].items():
                if coin["tests"][0]["majority"] == "yes":
                    certified = rule
                    break
        if p <= Q(1, 2):
            assert not certified
            summary.update(decision="no", method="pair")
        elif (
            b == results["leader"]
            and results["independent"]["mean_leader_first"][0] > 5 * 10**14
        ):
            summary.update(decision="yes", method="product")
        else:
            schedule = None
            if not certified or sharp:
                schedule = improve(rows, b, p, j, sharp=bool(certified))
            if schedule is not None:
                lo = Q(schedule["lower"])
                assert Q(1, 2) < lo <= p
                summary.update(
                    decision="yes",
                    method="schedule",
                    schedule=schedule,
                    exact=(p == lo),
                )
            elif certified:
                summary.update(decision="yes", method=certified)
            else:
                proof = binary_limit.Bound(rows, b)
                duel = proof.decide(Q(1, 2))
                if duel and not proof.check(Q(1, 2), duel):
                    summary.update(decision="no", method="mix", duel=duel)
                else:
                    summary.update(decision="open")
        out.append(summary)
    return out
