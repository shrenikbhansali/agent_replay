"""One task-wide Bernoulli draw, plus independent choices within each branch.

Given a public option-score table, compute an exact pairwise lead probability
and rigorous simultaneous bounds. Save probability endpoints rounded outwards.
"""

from score_columns import signed
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from functools import reduce
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import numpy as np

from verify_majority import read_rows

ROOT = Path(__file__).resolve().parent
SCALE = 10**15
PRIMARY = Q(2, 3)
OTHER = [Q(1, 2), Q(11, 20), Q(3, 5), Q(3, 4), Q(4, 5)]
RULES = ("target", "incumbent", "gap")


def split(z, p):
    """Integer submasses for the upper p of a row. All tied choices are exchangeable."""
    assert 0 < p < 1
    view = tuple(map(int, z))
    n = len(view)
    x, y = p.numerator, p.denominator
    c = sorted(view, reverse=True)[(n * x - 1) // y]
    before = sum(t > c for t in view)
    tied = view.count(c)
    partial = n * x - y * before
    full = y * tied
    assert 0 < partial <= full
    a = [full if t > c else 0 if t < c else partial for t in view]
    assert sum(a) == n * tied * x
    b = [full - t for t in a]
    assert sum(b) == n * tied * (y - x)
    assert all(t + u == full for t, u in zip(a, b, strict=True))
    return a, b


def tails(x, row_weights, margins):
    """Multiply small histograms exactly and return P(sum >= margin)."""
    dist = {0: 1}
    for values, weights in zip(x, row_weights, strict=True):
        freq = Counter()
        for v, w in zip(values, weights, strict=True):
            if w:
                freq[int(v)] += w
        common = reduce(gcd, freq.values())
        if list(freq) == [0]:
            continue
        out = {}
        for v, w in freq.items():
            u = w // common
            for pos, value in dist.items():
                out[pos + v] = out.get(pos + v, 0) + u * value
        dist = out
    mass = sum(dist.values())
    mu = Q(sum(k * w for k, w in dist.items()), mass)
    var = Q(sum(k * k * w for k, w in dist.items()), mass) - mu**2
    return (
        mu,
        var,
        [Q(sum(w for k, w in dist.items() if k >= m), mass) for m in margins],
    )


def interval(a, b=None):
    if b is None:
        b = a
    assert 0 <= a <= b <= 1
    return [int(a * SCALE), -((-b * SCALE) // 1)]


def conditional(rows, target, leader, weights, margins):
    rows = signed(rows)
    n = rows[0].shape[1]
    data = {}
    for j in range(n):
        if j != target:
            data[j] = tails([v[:, target] - v[:, j] for v in rows], weights, margins)
    mu, var, direct = data[leader]
    tests = []
    for i, k in enumerate(margins):
        rivals = [v[2][i] for v in data.values()]
        # Bonferroni lower bound and weakest individual win probability.
        lower = max(Q(0), sum(rivals) - len(rivals) + 1)
        upper = min(rivals)
        assert 0 <= lower <= upper <= direct[i] <= 1
        tests.append((direct[i], lower, upper))
    return mu, var, tests


def moment(x):
    a = list(map(int, x))
    mu = Q(sum(a), len(a))
    return mu, Q(sum(t**2 for t in a), len(a)) - mu**2


def result(rows, meta, rule, p):
    rows = signed(rows)
    a, b = meta["order"][:2]
    den = meta["denominator"]
    label = meta["names"][b]
    points = [1, (den + 99) // 100, (den + 49) // 50]
    x = [v[:, b] - v[:, a] for v in rows]
    statistic = dict(
        target=[v[:, b] for v in rows], incumbent=[-v[:, a] for v in rows], gap=x
    )[rule]
    good, bad = zip(*(split(t, p) for t in statistic), strict=True)
    m1, s1, u1 = conditional(rows, b, a, good, points)
    m2, s2, u2 = conditional(rows, b, a, bad, points)
    means, vars_ = zip(*(moment(z) for z in x), strict=True)
    mu = sum(means)
    independent = sum(vars_)
    assert p * m1 + (1 - p) * m2 == mu
    between = p * (1 - p) * (m1 - m2) ** 2
    total = between + p * s1 + (1 - p) * s2
    out = {}
    for i, k in enumerate(points):
        c, d = u1[i], u2[i]
        win, low, high = [p * s + (1 - p) * t for s, t in zip(c, d, strict=True)]
        assert low <= high <= win
        out[str(k)] = dict(
            pair=interval(win),
            all=interval(low, high),
            majority="yes" if 2 * low > 1 else "no" if 2 * high <= 1 else "open",
            pair_high=interval(c[0]),
            pair_low=interval(d[0]),
            all_high=interval(*c[1:]),
            all_low=interval(*d[1:]),
        )
    return dict(
        rule=rule,
        p=str(p),
        target=label,
        rival=meta["names"][a],
        den=den,
        mean=str(mu),
        high=str(m1),
        low=str(m2),
        independent_var=str(independent),
        variance=str(total),
        between=str(between),
        margins=out,
    )


def execute(args):
    key, root, rule, p = args
    z = json.loads((root / "panels.json").read_text())[key]
    path = root / (key + ".npz")
    assert sha256(path.read_bytes()).hexdigest() == z["sha"]
    with np.load(path, allow_pickle=False) as f:
        rows = read_rows(f, z)
    r = result(rows, z, rule, p)
    return r


def run(key, root, jobs):
    assert key.split("_")[0] in ("joint", "original") and "_rmb_" not in key
    choices = [PRIMARY]
    if key.endswith(("_gpqa", "_ifeval")):
        choices.extend(OTHER)
    tasks = [(key, root, rule, p) for p in choices for rule in RULES]
    if jobs == 1:
        ans = [execute(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            ans = list(executor.map(execute, tasks))
    out = dict(key=key, scale=SCALE, primary=str(PRIMARY), results=ans)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    a = argparse.ArgumentParser()
    a.add_argument("key", nargs="+")
    a.add_argument("--root", type=Path, default=ROOT)
    a.add_argument("--jobs", type=int, default=1)
    a.add_argument("--save", type=Path)
    a.add_argument("--check", action="store_true")
    opt = a.parse_args()
    for name in opt.key:
        record = run(name, opt.root, opt.jobs)
        if opt.save:
            opt.save.mkdir(parents=True, exist_ok=True)
            f = opt.save / (name + ".json")
            if not f.exists() and not opt.check:
                f.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
            assert record == json.loads(f.read_text())
        print(name, flush=True)
        for row in record["results"]:
            event = row["margins"]["1"]
            print(
                row["rule"],
                row["p"],
                event["pair"],
                event["all"],
                event["majority"],
                flush=True,
            )
