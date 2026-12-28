"""Predict a majority from disjoint questions and check a single reference total."""

from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from math import sqrt
import numpy as np
import binary_law as law
from binary_cases import upper


def assignment(task, identifiers):
    assert len(set(identifiers)) == len(identifiers) >= 5

    def ticket(i):
        s = f"pilot-20261228/{task}/{identifiers[i]}".encode("ascii")
        return sha256(s).digest(), identifiers[i]

    ids = sorted(range(len(identifiers)), key=ticket)
    p = set(ids[: len(ids) // 5])
    return [i in p for i in range(len(ids))]


def fractions(rows):
    m = rows[0].shape[1]
    assert all(
        v.ndim == 2
        and v.shape[1] == m
        and v.dtype.kind == "i"
        and not (v < 0).any()
        and not (v > 1).any()
        for v in rows
    )
    return [
        sum(Q(int(x[:, j].sum()), len(x)) for x in rows) / len(rows) for j in range(m)
    ]


def paired(rows, t, j):
    # c,d count the favorable and adverse disagreements.
    v = Counter()
    for r in rows:
        q = int(r[:, t].sum())
        z = r[:, t] - r[:, j]
        v[len(r), q, int((z > 0).sum()), int((z < 0).sum())] += 1
    delta = var = lift = naive = Q(0)
    p = Q(2, 3)
    for (n, h, c, d), mult in v.items():
        q = Q(h, n)
        a = Q(-d, n - h) if h < n else Q(0)
        b = Q(c, h) if h else Q(0)
        assert a <= 0 <= b
        inc = min(q, p) / p - q
        mu = Q(c - d, n)
        assert (1 - q) * a + q * b == mu
        delta += mult * mu
        var += mult * (Q(c + d, n) - mu**2)
        lift += mult * inc * (b - a)
        naive += mult * inc
    k = len(rows)
    return dict(
        diff=delta / k,
        var=var / (k * k),
        conditional=(delta + lift) / k,
        own=(delta + naive) / k,
    )


def diagnostics(rows, target, lead, means):
    limits = upper(rows, target)
    pairs = {i: paired(rows, target, i) for i in range(len(means)) if i != target}
    assert all(z["diff"] == means[target] - means[i] for i, z in pairs.items())
    assert pairs[lead]["diff"] == min(p["diff"] for p in pairs.values()) <= 0
    f = min(p["conditional"] for p in pairs.values())
    s = pairs[lead]
    vals = dict(
        conditional=f,
        deficit=s["diff"],
        variance=s["var"],
        ceiling=min(limits.values()),
        own=s["own"],
    )
    # -deficit^2 / variance orders the same way as a nonpositive standardized gap.
    z = -(s["diff"] ** 2) / s["var"] if s["var"] else (Q(0) if not s["diff"] else None)
    return dict(
        target=int(target),
        predict=f > 0,
        sd=sqrt(s["var"]),
        z=-sqrt(-z) if z is not None else None,
        high=[str(y["conditional"]) for y in pairs.values()],
        opponents=list(pairs),
        score={
            k: str(v) if v is not None else None
            for k, v in dict(**vals, standardized=z).items()
        },
    )


def rank(means):
    return sorted(range(len(means)), key=lambda t: (-means[t], t))


def predict(rows):
    means = fractions(rows)
    ids = rank(means)
    return dict(
        n=len(rows),
        means=list(map(str, means)),
        order=ids,
        decisions=[diagnostics(rows, t, ids[0], means) for t in ids[1:]],
    )


def refcheck(rows, target, who, m, win):
    # Read just the designated scores. Every model gets the exact same display.
    values = [x[:, who] for x in rows]
    h, t = zip(*(law.split(x[:, target]) for x in rows), strict=True)
    iid = law.offset_law(values)
    left = law.offset_law(values, h)
    right = law.offset_law(values, t)
    out = law.band(iid, m, sum(int(z[0]) for z in values))

    def alarm(u):
        a, b = law.tails(u, [out["lo"], out["hi"] + 1])
        return 1 - a + b

    lo, hi = alarm(right), alarm(left)
    p = (2 * hi + lo) / 3
    assert list(law.interval(alarm(iid))) == list(out["size"])
    out.update(
        high=law.interval(hi),
        low=law.interval(lo),
        coin=law.interval(p),
        miss_and_win=law.interval(
            max(0, Q(win[0], 10**15) - p), min(1 - p, Q(win[1], 10**15))
        ),
    )
    return out


def evaluate(held, old, ref=None):
    leading = old["order"][0]
    runner = old["order"][1]
    means = fractions(held)
    order = rank(means)
    active = []
    for pred in old["decisions"]:
        t = pred["target"]
        result = law.one_coin(held, t, leading, [1], "grade")
        probs = result["tests"][0]
        stats = [paired(held, t, j)["conditional"] for j in pred["opponents"]]
        assert all(
            h * len(held) == Q(result["high"]["mean"][str(j)])
            for j, h in zip(pred["opponents"], stats, strict=True)
        )
        active.append(
            dict(
                target=t,
                win=probs,
                high_minimum=str(min(stats)),
                rank=order.index(t) + 1,
                correct=None
                if probs["majority"] == "open"
                else pred["predict"] == (probs["majority"] == "yes"),
            )
        )
    result = dict(n=len(held), means=list(map(str, means)), order=order, outcome=active)
    if ref is not None:
        m = len(means)
        assert len(ref) == len(held)
        for a, b in zip(held, ref, strict=True):
            assert np.array_equal(a, b[:, :m])
        out = active[0]["win"]["all"]
        result["reference"] = {
            "extra": refcheck(ref, runner, 6, m, out),
            "alone": refcheck(ref, runner, 6, 1, out),
            "leader": refcheck(ref, runner, leading, m, out),
            "target": refcheck(ref, runner, runner, m, out),
        }
        fs = [refcheck(ref, runner, j, m, out) for j in range(m)]
        result["reference"]["roster"] = dict(
            union_coin=min(10**15, sum(x["coin"][1] for x in fs)),
            union_null=min(10**15, sum(x["size"][1] for x in fs)),
            max_lower=max(x["coin"][0] for x in fs),
            members=fs,
        )
    return result


def run(task, identifiers, data, m, reference):
    ids = assignment(task, identifiers)
    assert len(data) == len(ids) and data[0].shape[1] >= m
    main = [z[:, :m] for z in data]
    train = [r for r, b in zip(main, ids, strict=True) if b]
    rest = [r for r, b in zip(main, ids, strict=True) if not b]
    ref = [r for r, b in zip(data, ids, strict=True) if not b] if reference else None
    forecast = predict(train)
    return dict(
        split=sha256(bytes(ids)).hexdigest(),
        pilot=forecast,
        test=evaluate(rest, forecast, ref),
    )


def comparison(x, y):
    # +1 for x>y, missing z represents minus infinity.
    if x is None or y is None:
        return int(x is not None) - int(y is not None)
    return int(Q(x) > Q(y)) - int(Q(x) < Q(y))


def counts(records):
    bytask = []
    group = []
    for k, info in records.items():
        preds = info["pilot"]["decisions"]
        facts = info["test"]["outcome"]
        for i, (p, f) in enumerate(zip(preds, facts, strict=True)):
            assert p["target"] == f["target"]
            group.append((k, i, p, f))
        bytask.append(k)
    unresolved = sum(f["correct"] is None for _, _, _, f in group)
    # For a pessimistic comparison count every cross-label pair with an unresolved member
    # against us and in favor of alternatives when exact enumeration is impractical.
    if unresolved > 14:
        return dict(
            uncertain=unresolved,
            n=len(group),
            decision=False,
            reason="too many unresolved decisions",
        )
    scales = list(group[0][2]["score"])
    values = []
    for choices in product([False, True], repeat=unresolved):
        j = iter(choices)
        y = [
            f["win"]["majority"] == "yes" if f["correct"] is not None else next(j)
            for _, _, _, f in group
        ]
        good = [p["predict"] == z for z, (_, _, p, _) in zip(y, group, strict=True)]
        pairs = [
            (a, b)
            for a in range(len(group))
            if y[a]
            for b in range(len(group))
            if not y[b]
        ]
        auc = (
            {
                k: Q(
                    sum(
                        1 + comparison(group[a][2]["score"][k], group[b][2]["score"][k])
                        for a, b in pairs
                    ),
                    2 * len(pairs),
                )
                for k in scales
            }
            if pairs
            else {}
        )
        other = ("deficit", "variance", "standardized")
        h = sum(c for c, g in zip(good, group, strict=True) if g[1] == 0)
        eligible = (
            bool(pairs) and 4 * h >= 3 * len(bytask) and 5 * sum(good) >= 4 * len(group)
        )
        clear = eligible and all(auc["conditional"] > auc[k] for k in other)
        values.append(
            (
                sum(good),
                h,
                sum(y),
                auc,
                clear,
                clear and auc["conditional"] > auc["own"],
            )
        )
    A = [v[3] for v in values]
    ranges = {
        k: [min(v[i] for v in values), max(v[i] for v in values)]
        for i, k in enumerate(("correct", "runners", "positive"))
    }
    auc = (
        {
            k: [str(min(a[k] for a in A if a)), str(max(a[k] for a in A if a))]
            for k in scales
        }
        if any(A)
        else {}
    )
    return dict(
        uncertain=unresolved,
        n=len(group),
        tasks=bytask,
        **ranges,
        auc=auc,
        potentially_single_class=not all(A),
        decision=all(v[4] for v in values),
        adds_to_target=all(v[5] for v in values),
    )
