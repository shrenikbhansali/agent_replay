"""Blind output-layer matching. All demonstrations use the existing public panel."""

import argparse
import json
import time
from pathlib import Path
import numpy as np

import expand as ext
import heads
import decisions
import readout as ro

DESIGN = "01c0fe06b0e37acad7505f46e343b038f2c32b6bf91a0d451f14e7dfd4c267c8"
SPLITS = 32
K = 128
PROXY = ("provisional", "absolute", "all_pairs")


def feature_matrix(hists, predictors, splits, mode):
    """Column 0 is unsplit. Other columns are two independent, centered halves."""
    w = []
    for h, p in zip(hists, predictors, strict=True):
        v = [p["w"]]
        for mask in splits:
            v.extend(decisions.coordinates(*h[0], mode, t) for t in (mask, ~mask))
        w.append(np.vstack(v))
    a = np.stack(w)
    assert np.all(np.isfinite(a))
    np.testing.assert_allclose(np.linalg.norm(a, axis=2), 1, atol=1.0e-10)
    assert not np.any(a[:, 1::2] * a[:, 2::2])
    return np.ascontiguousarray(a.reshape(-1, a.shape[-1]).T, np.float32)


def project(cache, names, w):
    norms = []
    vectors = []
    dot = []
    cosine = []
    now = time.monotonic()
    for k in names:
        rows = 0.0
        total = np.zeros((heads.D, w.shape[1]), np.float64)
        for s, x in ro.chunks(cache, k, 2048):
            total += x.T @ w[s]
            rows += np.sum(x * x, dtype=np.float64)
        v = total.T.reshape(len(names), 1 + 2 * SPLITS, -1)
        c = np.sum(v[:, 1::2] * v[:, 2::2], axis=2)
        radii = np.linalg.norm(v[:, 1:], axis=2)
        dot.append(c / rows)
        cosine.append(c / radii[:, ::2] / radii[:, 1::2])
        norms.append(np.sqrt(rows))
        vectors.append(v[:, 0, :].copy())
        print("mapped", k, round(time.monotonic() - now, 2), flush=True)
    return np.stack(vectors), np.array(norms), np.stack(dot), np.stack(cosine)


def calibrate(x, norms, i, j):
    """Use neither model i nor labels of file j to construct any of the three axes."""
    rows = np.delete(np.arange(len(x)), i)
    cols = np.delete(np.arange(len(x)), j)
    table = x[np.ix_(rows, cols)]
    sizes = np.linalg.norm(table, axis=2)
    assert np.all(sizes > 0)
    cost = np.log(sizes / norms[rows, None])
    _, assignment = ext.optimal(cost)
    unit = table / sizes[:, :, None]
    p = unit[np.arange(len(rows)), assignment]
    eig, u = np.linalg.eigh(p @ p.T)
    v = p.T @ u[:, -1]
    axes = np.stack([ro.unit(p.sum(0)), ro.unit(v), ro.unit(unit.sum((0, 1)))])
    return axes, float(eig[-1] / len(p))


def all_directions(x, norms):
    n = len(x)
    vec = np.zeros((n, n, len(PROXY), x.shape[2]))
    frac = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            vec[i, j], frac[i, j] = calibrate(x, norms, i, j)
    return vec, frac


def trial_stats(key, matrices):
    n = len(matrices)
    methods = []
    for s in matrices:
        _, perm = ext.optimal(s)
        d = np.diag(s)
        rival = s.copy()
        np.fill_diagonal(rival, -np.inf)
        methods.append(
            [
                np.sum(perm == np.arange(len(s))),
                np.sum(d > rival.max(1) + 1e-11),
                np.sum(d > rival.max(0) + 1e-11),
                np.sum(d > 0),
            ]
        )
    z = np.array(methods, dtype=int)
    return dict(
        method=key,
        n=n,
        order=["assignment", "row", "column", "positive"],
        values=z.tolist(),
        mean=z.mean(0).tolist(),
        perfect=(z == matrices.shape[1]).sum(0).tolist(),
        percentiles=np.quantile(z, [0.05, 0.5, 0.95], axis=0).tolist(),
    )


def scores(random, directions, features, cache, names):
    n = len(names)
    result = np.zeros((n, n, len(PROXY)))
    noise = np.zeros((K, n, n))
    for i, k in enumerate(names):
        vec = np.vstack((directions[i].reshape(n * len(PROXY), -1), random))
        f = np.ascontiguousarray(vec.T, dtype=np.float32)
        y = np.zeros((heads.N, len(vec)), np.float32)
        for s, v in ro.chunks(cache, k, 2048):
            y[s] = v @ f
        for j, p in enumerate(features):
            result[i, j] = [ro.signed(p, y[:, j * len(PROXY) + c]) for c in range(len(PROXY))]
            for h in range(K):
                noise[h, i, j] = ro.signed(p, y[:, n * len(PROXY) + h])
    assert np.isfinite(result).all() and np.isfinite(noise).all()
    return result, noise


def audit(x, norms):
    rng = np.random.default_rng(5182)
    n = len(x)
    p = rng.permutation(n)
    q = rng.permutation(n)
    axes, r = all_directions(x, norms)
    ap, f = all_directions(x[np.ix_(p, q)], norms[p])
    np.testing.assert_allclose(f, r[np.ix_(p, q)], atol=1e-8)
    # Singular directions are defined up to a sign.
    dots = (ap * axes[np.ix_(p, q)]).sum(-1)
    dots[:, :, 1] = abs(dots[:, :, 1])
    np.testing.assert_allclose(dots, 1, atol=1e-8)
    random_sign = rng.choice([-1, 1], size=(1, n, 1))
    ar, _ = all_directions(x * random_sign, norms)
    rev = abs((ar[:, :, 1] * axes[:, :, 1]).sum(-1))
    np.testing.assert_allclose(rev, 1, atol=1.0e-8)
    y = x.copy()
    y[0] = rng.standard_normal(y[0].shape)
    y[:, 1] = rng.standard_normal(y[:, 1].shape)
    z, _ = calibrate(y, norms, 0, 1)
    np.testing.assert_allclose(z, axes[0, 1], atol=1.0e-10)
    return axes, r


def matrix_study(cache, names, features, x, norms, dot, cos, random):
    axes, frac = audit(x, norms)
    raw, noise = scores(random, axes, features, cache, names)
    norm = np.linalg.norm(x, axis=2) / norms[:, None]
    panels = {"norm": ext.summarize(norm, names)}
    for k, label in enumerate(PROXY):
        v = raw[:, :, k]
        if label == "absolute":
            v = abs(v)
        panels[label] = ext.summarize(v, names, False)
    spread = {}
    for label, c in (("dot", dot), ("cosine", cos)):
        panels[label] = ext.summarize(c.mean(2), names, False)
        spread[label] = trial_stats(label, c.transpose(2, 0, 1))
    for mode, s in (("normal", noise), ("abs_normal", abs(noise))):
        spread[mode] = trial_stats(mode, s)
    print(
        "panel",
        len(names),
        {k: (v["row"]["first"], v["column"]["first"], v["sum"]["correct"]) for k, v in panels.items()},
        flush=True,
    )
    return dict(names=list(names), matches=panels, spread=spread, eigen_fraction=frac.tolist())


def run(cache, path):
    design = Path(__file__).resolve().parents[2] / "prereg/v4_unmatched.md"
    assert heads.digest(design) == DESIGN
    main = path / "head_readout.json"
    more = path / "second.json"
    hist, null, _ = ext.inputs(cache, json.loads(main.read_text()))
    companion = json.loads(more.read_text())
    assert companion["source"] == heads.digest(Path(ext.__file__))
    rng = np.random.default_rng(146428)
    cells = np.vstack([rng.permutation(heads.N) < heads.N // 2 for _ in range(SPLITS)])
    noise = np.random.default_rng(146429).standard_normal((K, heads.D))
    noise /= np.linalg.norm(noise, axis=1)[:, None]
    results = {}
    cut = len(ext.OLD)
    for label, mode, names, source in (
        ("tail", "tail", ext.NAMES, hist),
        ("all", "all", ext.NAMES, hist),
        ("permuted", "tail", ext.EXTRA, null),
    ):
        h = [source[k] for k in names]
        pred = [ro.predictor(a, mode) for a in h]
        w = feature_matrix(h, pred, cells, mode)
        x, m, d, c = project(cache, names, w)
        del w
        panels = {}
        index = {"new": slice(-len(ext.EXTRA), None)}
        if label != "permuted":
            index.update(original=slice(0, cut), mixed=slice(None))
        for tag, ix in index.items():
            study = matrix_study(
                cache, names[ix], pred[ix], x[ix, ix], m[ix], d[ix, ix], c[ix, ix], noise
            )
            if tag != "original":
                ref = companion["results"]["change_" + label][tag]["scores"]
                np.testing.assert_allclose(
                    study["matches"]["norm"]["scores"], ref, atol=1.0e-7, rtol=1.0e-5
                )
            panels[tag] = study
        results[label] = panels
    return dict(
        protocol=DESIGN,
        source=heads.digest(Path(__file__)),
        first=heads.digest(main),
        second=heads.digest(more),
        panels=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    r = run(a.cache, a.path)
    out = a.path / "unmatched.json"
    if a.check or out.exists():
        ro.verify(r, json.loads(out.read_text()))
    else:
        with out.open("x") as f:
            json.dump(r, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
