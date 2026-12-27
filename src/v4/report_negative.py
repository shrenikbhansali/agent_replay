"""Recover which of two equal-rated answers was rejected. Aggregate outcomes only."""

import argparse
from math import sqrt
import numpy as np

from tiebench import hx, save_json, load_json, sha256_file
from . import negative_score as sc

h = sc.h
BOOT = 10000
STAT = ("win", "shift", "raw", "norm")


def score(x, b, l, pairs):
    """Rows are continuations. Indices in pairs define the positive contrast."""
    assert x.shape == b.shape == l.shape and len(x.shape) == 1
    assert (l > 0).all()
    j, k = pairs.T
    a = x - b
    win = lambda v: 50 * (1 + np.sign(v))
    d = a[j] - a[k]
    return np.column_stack((win(d), d / h.SCALE, win(x[j] - x[k]), win(a[j] * l[k] - a[k] * l[j])))


def reduce(rows, policies, l, clip):
    """Average within prompt, counting all alternative non-selected losers equally."""
    lens = np.array([len(r["pairs"]) for r in rows], int)
    assert len(rows) == len({r["q"] for r in rows})
    assert (lens > 0).all()
    start = np.cumsum(lens) - lens
    pairs = np.asarray([z for r in rows for z in r["pairs"]], int)
    assert pairs.shape == (lens.sum(), 2) and pairs.min() >= 0 and pairs.max() < len(l)
    assert (pairs[:, 0] != pairs[:, 1]).all()
    base = policies[sc.BASE, 0]
    values = {}
    for k, a in policies.items():
        z = score(a, base, l, pairs)
        values[k] = np.add.reduceat(z, start, 0) / lens[:, None]
    any_clip = np.logical_or.reduceat(clip[pairs].any(1), start)
    return values, any_clip


def by_model(values, seeds, arms):
    public = values[sc.PUBLIC, 0]
    keys = {"public": public}
    per_seed = {}
    for a in arms:
        parts = [values[a, s] for s in seeds]
        keys[a] = np.mean(parts, axis=0)
        for x, t in zip(parts, seeds, strict=True):
            per_seed[f"{a}_{t}"] = x
    keys["public_minus_released"] = public - keys["released"]
    if "reversed" in arms:
        keys["released_minus_reversed"] = keys["released"] - keys["reversed"]
    return keys, per_seed


def wilson(w, n, z=1.959963984540054):
    """Wilson score interval in percentage points, for integer Bernoulli outcomes."""
    assert n > 0 and 0 <= w <= n and float(w).is_integer()
    p = w / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    half = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [100 * max(0.0, m - half), 100 * min(1.0, m + half)]


def limits(y, draws, rng):
    """Prompt bootstrap with common resamples and no pooling of different panels."""
    n = len(y)
    assert n > 0
    prob = np.full(n, 1.0 / n)
    sims = []
    for j in range(0, draws, 100):
        x = rng.multinomial(n, prob, size=min(draws - j, 100))
        sims.append((x.astype(float) @ y) / n)
    return np.percentile(np.concatenate(sims), [2.5, 97.5], axis=0)


def summarize(keys, per_seed, keep, draws, rng):
    n = int(keep.sum())
    if n == 0:
        return dict(n=0)
    pub = keys["public"][keep, 0]
    bernoulli = np.isin(pub, [0, 100]).all()
    y = np.column_stack([x[keep] for x in keys.values()])
    out = dict(
        n=n,
        columns=list(STAT),
        estimates={},
        seed_means={k: z[keep].mean(0).tolist() for k, z in per_seed.items()},
    )
    if bernoulli:
        total = int(np.count_nonzero(pub))
        out.update(public_count=total, public_wilson=wilson(total, n))
    lo, hi = limits(y, draws, rng)
    val = y.mean(0)
    for i, k in enumerate(keys):
        out["estimates"][k] = {
            s: dict(point=float(val[j]), ci95=[float(lo[j]), float(hi[j])])
            for j, s in enumerate(STAT, start=i * len(STAT))
        }
    return out


def masks(key, rows):
    def col(k):
        return np.asarray([r[k] for r in rows], bool)

    f = {"all": np.ones(len(rows), bool)}
    eligible = np.array([len(r["new_batches"]) == len(h.SEEDS) for r in rows], bool)
    if key == "exchange_train_train":
        f["all_seeds"] = eligible
    if key == "original":
        for strict, z in [("strict", col("strict")), ("ties", ~col("strict"))]:
            f[strict] = z
            f[strict + "_fresh"] = z & ~col("prior") & ~col("old_ws")
            f[strict + "_modern_train"] = z & col("current")
            f[strict + "_modern_unseen"] = z & ~col("current_ws")
    if key == "reversal":
        f.update(
            strict=col("strict"),
            strict_all=col("strict") & eligible,
            fix=col("fix"),
            strict_fix=col("fix") & col("strict"),
            all_seeds=eligible,
        )
    if key.startswith("lower_"):
        alt = col("current") if key.startswith("lower_oct24") else col("old")
        f.update(other_train=alt, other_missing=~alt)
        if key == "lower_current_train":
            f["all_seeds"] = eligible
    return f


def analyze(key, rows, policies, length, clip, seeds, arms, draws=BOOT):
    if not rows:
        return dict(all=dict(n=0))
    values, trunc = reduce(rows, policies, length, clip)
    grouped, per_seed = by_model(values, seeds, arms)
    seen = {}
    out = {}
    for name, keep in masks(key, rows).items():
        for part, mask in [(name, keep), (name + "_unclipped", keep & ~trunc)]:
            sig = hx([key, mask.tolist()])
            if sig not in seen:
                seed = int(sig[:15], 16)
                seen[sig] = summarize(grouped, per_seed, mask, draws, np.random.default_rng(seed))
            out[part] = seen[sig]
    return out


def show(z):
    for k, x in z.items():
        if k.endswith("_unclipped") or x["n"] == 0:
            continue
        print(k, x["n"], *(round(v["win"]["point"], 2) for v in x["estimates"].values()), flush=True)


def run(n, extra, check):
    seeds = h.SEEDS[:n]
    arms = h.ARMS if extra else ["released"]
    order = [(sc.BASE, 0), (sc.PUBLIC, 0)] + [(a, s) for s in seeds for a in arms]
    policies = {}
    checks = {}
    for key in order:
        z, l, t, d = sc.read(*key, check=check)
        if not policies:
            length, clip = l, t
        else:
            assert np.array_equal(l, length) and np.array_equal(t, clip)
        policies[key] = z
        checks[f"{key[0]}_{key[1]}"] = d
    panels = {}
    data = sc.bank.read()
    for name, rows in data.items():
        print(name, flush=True)
        result = analyze(name, rows, policies, length, clip, seeds, arms)
        show(result)
        panels[name] = result
    win = panels["exchange_train_train"]["all_seeds"]["estimates"]
    passed = win["public"]["win"]["ci95"][0] > 50 and win["released"]["win"]["ci95"][1] < 50
    out = dict(
        n=n,
        arms=list(arms),
        seeds=list(seeds),
        inputs=sc.INPUTS,
        receipts=checks,
        draws=BOOT,
        panels=panels,
        analysis=sha256_file(__file__),
        preliminary=n != len(h.SEEDS),
        joint_direction=bool(passed),
    )
    path = sc.v.PATH / f"negative_{'full' if extra else 'main'}_{n}.json"
    if path.exists():
        assert load_json(path) == out
    else:
        print(save_json(path, out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--n", type=int, default=3, choices=(1, 2, 3))
    p.add_argument("--controls", action="store_true")
    a = p.parse_args()
    run(a.n, a.controls, a.check)
