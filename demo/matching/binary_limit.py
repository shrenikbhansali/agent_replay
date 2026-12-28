"""The two limiting win probabilities on replicated finite binary score tables.

All positive and negative decisions are certified by rational arithmetic.
An LP suggests small mixtures of rivals or of high-branch assignments.
"""

from collections import Counter
from fractions import Fraction as Q
from math import gcd, lcm

import numpy as np


def restricted(rows, b):
    """Joint target bits followed by independent conditional choices."""
    evidence = {}
    caps = []
    for j in range(rows[0].shape[1]):
        if j == b:
            continue
        terms = Counter()
        for a in rows:
            u = a[:, b]
            w = a[:, j]
            terms[len(a), int(u.sum()), int(w.sum()), int(u @ w)] += 1
        edges = Counter()
        right = Q(0)
        for (n, h, s, c), multiplicity in terms.items():
            q = Q(h, n)
            fail = Q(c - s, n - h) if h < n else Q(0)
            success = Q(h - c, h) if h else Q(0)
            assert fail <= 0 <= success
            right += multiplicity * (success if h else fail)
            if h:
                edges[q] += multiplicity * (success - fail)
        slope = right
        last = area = Q(0)
        cap = None
        if right > 0:
            for pt in sorted(set(edges) | {Q(1)}):
                change = (pt - last) * slope
                if area + change <= 0:
                    assert slope < 0
                    cap = last - area / slope
                    break
                area += change
                slope -= edges[pt]
                last = pt
            if cap is None:
                cap = Q(1)
        elif right < 0:
            cap = Q(0)
        if cap is not None:
            caps.append((cap, j))
        evidence[str(j)] = dict(
            zero_plus=str(right), limit=str(cap) if cap is not None else None
        )
    certified = all(Q(s["zero_plus"]) > 0 for s in evidence.values())
    bound, limiting = min(caps) if caps else (None, None)
    if not certified and not any(Q(s["zero_plus"]) < 0 for s in evidence.values()):
        bound = limiting = None
    return dict(
        by_rival=evidence,
        positive=certified,
        limit=str(bound) if bound is not None else None,
        limiting=limiting,
    )


def integer(x, limit):
    v = np.maximum(x, 0.0)
    assert v.sum() > 0
    v = v / v.sum()
    approx = [Q(float(z)).limit_denominator(1024) for z in v]
    den = lcm(*(y.denominator for y in approx))
    if den <= limit and sum(approx) == 1:
        return [int(y * den) for y in approx]
    w = [round(float(t) * limit) for t in v]
    g = gcd(*w)
    assert g > 0
    return [int(t // g) for t in w]


class Bound:
    def __init__(self, rows, b):
        self.n = len(rows)
        self.rivals = [j for j in range(rows[0].shape[1]) if j != b]
        self.m = len(self.rivals)
        self.L = lcm(*map(len, rows))
        assert self.n < 20000 and self.L <= 120 and 0 < self.m <= 15
        self.blocks = {}
        self.cache = {}
        for n in set(map(len, rows)):
            raw = np.stack([v for v in rows if len(v) == n]).astype(np.int64)
            assert raw.min() >= 0 and raw.max() <= 1
            self.blocks[n] = raw[:, :, b, None] - raw[:, :, self.rivals]

    def policy(self, w):
        # A fixed, reproducible order optimizes one scalarized gap for *all* p.
        # Aggregate its ordered rows once. Entry i represents one 1/L segment.
        tag = tuple(map(int, w))
        assert len(tag) == self.m and min(tag) >= 0 and 0 < sum(tag) <= 10**10
        if tag not in self.cache:
            data = np.zeros((self.L, self.m), np.int64)
            for n, block in self.blocks.items():
                proj = block @ np.asarray(tag, np.int64)
                order = np.argsort(-proj, kind="stable", axis=1)
                sorted_block = block[np.arange(len(block))[:, None], order]
                data += np.repeat(sorted_block.sum(0), self.L // n, axis=0)
            self.cache[tag] = data
        return self.cache[tag]

    def lookup(self, w, p):
        # Numerators of p times conditional means with denominator L * p.denominator.
        assert Q(0) < p <= 1 and p.denominator <= 10**9
        i, t = divmod(p.numerator * self.L, p.denominator)
        block = self.policy(w)
        sums = block[:i].sum(0) * p.denominator
        if t:
            sums += t * block[i]
        return [int(v) for v in sums]

    def check(self, p, certificate):
        outcome = certificate["outcome"]
        if outcome == "exclude":
            w = certificate["weights"]
            v = self.lookup(w, p)
            assert sum(i * j for i, j in zip(w, v, strict=True)) <= 0
        else:
            assert outcome == "feasible"
            pairs = certificate["mix"]
            assert all(type(u) is int and 0 < u <= 10**10 for u, z in pairs)
            total = [0] * self.m
            for u, rule in pairs:
                total = [
                    a + u * b for a, b in zip(total, self.lookup(rule, p), strict=True)
                ]
            assert min(total) > 0
        return outcome == "feasible"

    def decide(self, p):
        from scipy.optimize import linprog

        # Try the simplest rules first. Additional columns persist across p.
        for w in np.eye(self.m, dtype=int).tolist():
            self.policy(w)
        for _ in range(192):
            rules = list(self.cache)
            samples = [self.lookup(w, p) for w in rules]
            for w, x in zip(rules, samples, strict=True):
                if sum(a * b for a, b in zip(w, x, strict=True)) <= 0:
                    return dict(outcome="exclude", weights=list(w))
                if min(x) > 0:
                    return dict(outcome="feasible", mix=[[1, list(w)]])
            dim = len(samples)
            costs = np.array(samples, dtype=float) / (self.L * p.denominator)
            z = linprog(
                np.r_[np.zeros(dim), -1.0],
                A_ub=np.c_[-costs.T, np.ones(self.m)],
                b_ub=np.zeros(self.m),
                A_eq=[np.r_[np.ones(dim), 0.0]],
                b_eq=[1.0],
                bounds=[(0, None)] * dim + [(None, None)],
                method="highs",
            )
            assert z.success
            for maxden in (10000, 1000000000):
                weights = integer(z.x[:-1], maxden)
                margins = [
                    sum(w * v for w, v in zip(weights, h, strict=True))
                    for h in zip(*samples, strict=True)
                ]
                if min(margins) > 0:
                    return dict(
                        outcome="feasible",
                        mix=[
                            [w, list(r)]
                            for w, r in zip(weights, rules, strict=True)
                            if w
                        ],
                    )
                w = integer(-z.ineqlin.marginals, maxden)
                v = self.lookup(w, p)
                if sum(t * e for t, e in zip(w, v, strict=True)) <= 0:
                    return dict(outcome="exclude", weights=w)
            if len(self.cache) == dim:
                return None
        return None

    def bound(self, bits=16):
        a, b = Q(0), Q(1)
        evidence = {}
        # A cap of one is automatic. Check p=1 to certify a strict expected winner.
        p = Q(1)
        for _ in range(bits + 1):
            cert = self.decide(p)
            if cert is None:
                if p != 1:
                    break
            elif self.check(p, cert):
                a = p
                evidence["lower"] = cert
            else:
                b = p
                evidence["upper"] = cert
            if a == b:
                break
            p = (a + b) / 2
        info = dict(lower=str(a), upper=str(b), evidence=evidence, rivals=self.rivals)
        self.validate(info)
        return info

    def validate(self, info):
        assert info["rivals"] == self.rivals
        x, y = Q(info["lower"]), Q(info["upper"])
        assert 0 <= x <= y <= 1
        if x > 0:
            assert self.check(x, info["evidence"]["lower"])
        if y < 1:
            assert not self.check(y, info["evidence"]["upper"])


def report(rows, b):
    right = restricted(rows, b)
    pair = Bound(rows, b).bound()
    if right["limit"] is not None:
        assert Q(right["limit"]) <= Q(pair["upper"])
    return dict(restricted=right, free=pair)
