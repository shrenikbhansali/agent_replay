"""Best possible fixed adjustments on a finite bank of preference comparisons."""

import argparse
from collections import Counter
import numpy as np

from tiebench import hx, load_json, save_json, sha256_file
from tiebench import offsets as off
from . import counterfactual_score as cf

PLAN = "494e858f1ef543fdd71192d80379de1702f89287c261ce8047d1141d3678be83"
BASE = "e65cdd1a6ceebaa7836220184aeeff91c438d2943612b13719657b128f6a24cd"
ROOT = cf.ROOT


def run_slice(x, y, groups, pred, which, eps=0.0, scale=True):
    l, r = off.requirements(x, y, which, eps)
    rec, cert = off.grouped(l, r, groups)
    rec["witness"] = hx(cert)
    if scale:
        a, b, impossible = off.scaled(l, r, pred)
        vals, proof = off.certify(a, b)
        assert vals["before"] + len(impossible) == rec["before"]
        rec["one"] = {k: m + len(impossible) for k, m in vals.items()}
        rec["one"].update(impossible=len(impossible), witness=hx([impossible.tolist(), proof]))
        assert rec["one"]["minimum"] >= rec["minimum"]
        assert rec["one"]["protected"] >= rec["protected"]
    return rec


def total(parts):
    values = Counter()
    keys = ("before", "n", "minimum", "protected")
    out = {k: sum(t[k] for t in parts) for k in keys}
    for t in parts:
        values.update(t["families"])
    out["families"] = dict(values)
    if all("one" in t for t in parts):
        out["one"] = {k: sum(t["one"][k] for t in parts) for k in keys}
    return out


def panel(x, y, groups, predict, which, clean, exact=False, main=True):
    """The per-seed envelope can change between runs. The pooled one cannot."""
    assert x.shape == y.shape and x.ndim == 2
    if exact:
        unit = int(round(cf.h.SCALE / cf.h.BETA))
        assert unit * cf.h.BETA == cf.h.SCALE

        def rounded(z):
            d = z * unit
            assert np.abs(d).max() < 2**50
            out = np.rint(d).astype(np.int64)
            np.testing.assert_allclose(d, out, atol=1e-6, rtol=0)
            return out

        x, y = rounded(x), rounded(y)
    else:
        unit = 1
    pred = predict * unit
    parts = [run_slice(a, b, groups, pred, which, scale=main) for a, b in zip(x, y, strict=True)]
    stats = total(parts)
    count = len(x)
    out = dict(unrestricted=stats, by_seed=parts)
    mean = run_slice(x.sum(0), y.sum(0), groups, pred * count, which, scale=main)
    out["mean"] = mean
    if not main:
        return out
    a, b = x.ravel(), y.ravel()
    serial = np.tile(groups, count)
    common = np.tile(pred, count)
    free = serial + np.repeat(np.arange(count) * (groups.max() + 1), len(groups))
    out["shared"] = run_slice(a, b, serial, common, which)
    assert out["shared"]["minimum"] >= stats["minimum"]
    stable = (np.min(np.sign(x), axis=0) == np.max(np.sign(x), axis=0)) & (
        np.min(np.sign(y), axis=0) == np.max(np.sign(y), axis=0)
    )
    for tag, sel in [("clean", clean), ("stable", stable)]:
        mask = np.tile(sel, count)
        out[tag] = run_slice(a[mask], b[mask], free[mask], common[mask], which, scale=False)
        out[tag + "_mean"] = run_slice(
            x.sum(0)[sel], y.sum(0)[sel], groups[sel], pred[sel] * count, which, scale=False
        )
    for eps in (0.01, 0.05):
        out["tol" + str(eps)] = run_slice(a, b, free, common, which, eps * unit, scale=False)
    return out


def study(rows, z, clip, roster, vectors, exact):
    ix, pairs, _, _, unmarked = cf.metrics.comparison("h4", roster, rows)
    orientation = np.where(pairs[:, 0] < pairs[:, 1], 1, -1)
    ids = np.sort(pairs, axis=1)
    groups = ids[:, 0] * len(roster) + ids[:, 1]
    clean = unmarked & (~clip[ix])
    a = cf.k.offset(vectors["linear"], ids)
    v = {k: x[:, ix] * orientation for k, x in z.items()}
    out = {}
    targets = [
        ("to_soft", "released", "tie_aware", "target"),
        ("reverse_soft", "reversed", "tie_aware", "target"),
        ("reconcile", "released", "reversed", "symmetric"),
    ]
    if "random" in v:
        targets.append(("random_soft", "random", "tie_aware", "target"))
    for key, p, q, obj in targets:
        r = panel(v[p], v[q], groups, a, obj, clean, exact)
        out[key] = r
        y = r["unrestricted"]
        print(
            key,
            y["n"],
            y["before"],
            y["minimum"],
            y["protected"],
            y["one"]["minimum"],
            "stable",
            r["stable"]["n"],
            r["stable"]["minimum"],
            flush=True,
        )
    if len(v["released"]) > 1:
        null = {}
        for arm, val in v.items():
            # Use all unordered pairs for symmetric, and all directed pairs for neutral-target errors.
            for obj in ("symmetric", "target"):
                pairs = [
                    (i, j)
                    for i in range(len(val))
                    for j in range(len(val))
                    if i != j and (obj == "target" or i < j)
                ]
                i, j = map(list, zip(*pairs, strict=True))
                null[arm + "_" + obj] = panel(val[i], val[j], groups, a, obj, clean, exact, main=False)[
                    "unrestricted"
                ]
        out["different_seeds"] = null
    return out


def run(mode, n, random):
    assert sha256_file(ROOT / "prereg/v4_offset_limit.md") == PLAN
    assert sha256_file(cf.DIR / "archive_3.json") == BASE
    assert sha256_file(cf.__file__) == load_json(cf.DIR / "archive_3.json")["implementation"]
    z = cf.fixed()
    if mode == "archive":
        bank, links = cf.archive(n)
    elif mode == "external":
        bank, links = cf.external(n, random)
    else:
        bank, links = cf.natural(mode, n)
    use = "natural_0" if mode in cf.d.MODELS else "archive"
    panels = {}
    for t, payload in bank.items():
        print(mode, t, flush=True)
        panels[t] = study(*payload, z["roster"], z["vectors"][use], mode == "archive")
    result = dict(
        prior=BASE,
        plan=PLAN,
        helper=sha256_file(off.__file__),
        analysis=sha256_file(__file__),
        cases=links,
        n=n,
        mode=mode,
        panels=panels,
    )
    dest = cf.DIR / ("offset_" + mode + ("_random" if random else "") + f"_{n}.json")
    if dest.exists():
        assert load_json(dest) == result
    else:
        print(save_json(dest, result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=cf.MODES)
    parser.add_argument("--n", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--random", action="store_true")
    opts = parser.parse_args()
    assert not opts.random or opts.mode == "external"
    run(opts.mode, opts.n, opts.random)
