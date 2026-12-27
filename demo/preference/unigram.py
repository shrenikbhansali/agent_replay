"""An unlabeled reference geometry for orienting candidate paired preferences.

The two signs must have identical anchors, even if every pair in a file is reversed.
All scoring works on public frequency aggregates and output matrices only.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np

import expand as ext
import exposure
import heads
import wide_source as src
import wide_score as wide

PLAN = "a0a52e1aeb9d29ae58ac5813418be1b7c78cba18be9362a54a52b3b8537ebefa"
N_RANDOM = 128


def unit(a):
    norm = np.linalg.norm(a, axis=0, keepdims=True)
    return np.divide(a, norm, out=np.zeros_like(a, dtype=float), where=norm > 0)


def center(a):
    return a - a.mean(0, keepdims=True)


def sumsq(a):
    return np.einsum("ij,ij->j", a, a, dtype=np.float64)


def ridge(base, z, iters=24):
    """Solve one centered ridge problem per column without building a Gram matrix."""
    w = np.ascontiguousarray(base, dtype=np.float32)
    penalty = (sumsq(w).sum() - len(w) * np.sum(w.mean(0, dtype=np.float64) ** 2)) / w.shape[1]
    if penalty <= 0:
        raise ValueError("Empty centered unembedding")
    b = (w.T @ center(z).astype(np.float32)).astype(np.float64)

    def op(x):
        u = w @ x.astype(np.float32)
        u -= u.mean(0, dtype=np.float64)
        return w.T @ u + penalty * x

    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    initial = sumsq(b)
    assert np.all(initial > 0)
    scale = initial.copy()
    for j in range(iters):
        live = scale > initial * 1e-14
        if not live.any():
            break
        q = op(p)
        den = (p * q).sum(0)
        if (den[live] <= 0).any():
            raise ValueError("Nonpositive curvature in a ridge fit")
        step = np.divide(scale, den, where=live, out=np.zeros_like(scale))
        x += p * step
        r -= q * step
        current = sumsq(r)
        p = r + p * np.divide(current, scale, where=live, out=np.zeros_like(scale))
        scale = current
        p[:, ~live] = 0
    residual = np.sqrt(sumsq(b - op(x)) / initial)
    return unit(x), dict(penalty=float(penalty), residual=residual.tolist())


def controls(n):
    hist = n.astype(float)
    return center(np.log1p(hist)), center(hist)


def anchor(base, n):
    z, counts = controls(n)
    h = unit((base.T @ unit(z).astype(np.float32)).astype(np.float64))
    freq = unit((base.T @ unit(counts).astype(np.float32)).astype(np.float64))
    reg, info = ridge(base, z)
    return {"log": h, "frequency": freq, "ridge": reg}, info


def weights(pair, mode="all"):
    n = pair.sum(0)
    keep = (n > 0) if mode != "tail" else (n >= 2) & (n <= 128)
    if not keep.any():
        raise ValueError("No token support")
    a, b = pair[:, keep].astype(float)
    bins = np.floor(np.log2(n[keep])).astype(int)
    raw = a - b if mode == "raw" else (a - b) / (a + b)
    return keep, bins, unit(demean(raw[:, None], bins))[:, 0]


def demean(v, g):
    v = v.astype(float)
    count = np.bincount(g)
    sums = np.zeros((len(count), v.shape[1]), float)
    np.add.at(sums, g, v)
    return v - (sums / np.maximum(1, count)[:, None])[g]


def signed(pair, v, mode="all"):
    mask, g, w = weights(pair, mode)
    a = unit(demean(np.asarray(v[mask]).reshape(mask.sum(), -1), g))
    return w @ a


def inner(a, b):
    return float(np.einsum("ij,ij->", a, b, dtype=np.float64))


def measure(base, delta, hist, null, anchors, drift, noise):
    """One checkpoint against candidate files. A row score is independent of other files."""
    names = list(hist)
    n = len(names)
    axes = unit(np.random.default_rng(146541).standard_normal((base.shape[1], 1)))
    packed = np.concatenate((*anchors.values(), axes, noise), axis=1)
    values = delta @ packed.astype(np.float32)
    primary = values[:, :n]
    mock = base @ anchors["log"].astype(np.float32)
    out = {}
    for i, k in enumerate(names):
        t = hist[k]
        v = primary[:, i]
        main = float(signed(t, v)[0])
        assert abs(main + signed(t[::-1], v)[0]) < 1e-10
        arr = {a: float(signed(t, values[:, j * n + i])[0]) for j, a in enumerate(anchors)}
        assert arr["log"] == main
        # Cross-check centering and the unit-norm calculation with the earlier feature routine.
        w = wide.feature(t)
        keep = t.sum(0) > 0
        assert np.allclose(w[keep], weights(t)[2])
        trial = signed(t, values[:, -N_RANDOM:])
        arr.update(
            tail=float(signed(t, v, "tail")[0]),
            raw=float(signed(t, v, "raw")[0]),
            mock=float(signed(t, -mock[:, i])[0]),
            residual=float(signed(t, v - drift * mock[:, i])[0]),
            absolute=abs(main),
            random=float(signed(t, values[:, len(anchors) * n])[0]),
        )
        if k in null:
            assert np.array_equal(t.sum(0), null[k].sum(0))
            arr.update(null=float(signed(null[k], v)[0]), null_raw=float(signed(null[k], v, "raw")[0]))
        out[k] = dict(metrics=arr, draws=trial.tolist())
    return out


def read(path):
    return json.loads(path.read_bytes())


def square(table, names, measures):
    stats = {}
    for k in measures:
        s = np.array([[table[q]["matches"][f]["metrics"][k] for f in names] for q in names])
        v = ext.summarize(s, names, False)
        v.update(
            positive=int((s.diagonal() > 0).sum()),
            minimum=float(s.diagonal().min()),
            median=float(np.median(s.diagonal())),
        )
        stats[k] = v
    draws = np.array([table[q]["matches"][q]["draws"] for q in names])
    summary = dict(
        minimum=int(np.min((draws > 0).sum(0))),
        maximum=int(np.max((draws > 0).sum(0))),
        all_positive=int((draws > 0).all(0).sum()),
        trials=N_RANDOM,
    )
    print(
        len(names),
        {
            k: [v["positive"], v["row"]["first"], v["column"]["first"], v["sum"]["correct"]]
            for k, v in stats.items()
        },
        "random",
        summary,
        flush=True,
    )
    return dict(names=list(names), statistics=stats, random=summary)


def matrix_of(pair, n):
    w = np.empty((n, pair[0][0].shape[1]), np.float32)
    d = np.empty_like(w)
    for i in range(0, n, 1024):
        ix = slice(i, min(i + 1024, n))
        w[ix] = src.cast(pair[0][0][ix], pair[0][1])
        d[ix] = src.cast(pair[1][0][ix], pair[1][1]) - w[ix]
    return w, d


def random(d):
    return unit(np.random.default_rng(146542).standard_normal((d, N_RANDOM)))


def experiment(base, delta, hist, null, coef=None):
    counts = np.column_stack([v.sum(0) for v in hist.values()])
    axes, report = coef if coef is not None else anchor(base, counts)
    drift = inner(base, delta) / inner(base, base)
    results = measure(base, delta, hist, null, axes, drift, random(base.shape[1]))
    return dict(shape=list(base.shape), drift=drift, ridge=report, matches=results)


def setup():
    design = Path(__file__).resolve().parents[2] / "prereg/v4_unigram.md"
    assert heads.digest(design) == PLAN
    return dict(protocol=PLAN, program=heads.digest(Path(__file__)), draws=N_RANDOM)


def tulu(cache, root):
    before = root / "head_readout.json"
    inputs = setup()
    histograms, nulls, _ = ext.inputs(cache, read(before))
    hist = {k: histograms[k][0, :, 3:] for k in ext.NAMES}
    hist["strict"] = exposure.read(cache, "help")[0]["inverted"][0, :, 3:]
    null = {k: nulls[k][0, :, 3:] for k in ext.EXTRA}

    def get(k):
        w = np.memmap(heads.location(cache, k)[0], dtype="<u2", mode="r", shape=(heads.N, heads.D))
        return src.cast(w[3:], "BF16")

    t = time.monotonic()
    base = get("base")
    coef = anchor(base, np.column_stack([v.sum(0) for v in hist.values()]))
    table = {}
    for k in ext.NAMES:
        delta = get(k) - base
        table[k] = experiment(base, delta, hist, null, coef)
        print(
            k,
            round(time.monotonic() - t, 1),
            round(table[k]["matches"][k]["metrics"]["log"], 5),
            flush=True,
        )
    controls = set(table["help"]["matches"]["help"]["metrics"])
    extra = controls | {"null", "null_raw"}
    panels = {
        k: square(table, names, sorted(extra if k == "ten" else controls))
        for k, names in (("seven", ext.OLD), ("ten", ext.EXTRA), ("mixed", ext.NAMES))
    }
    strict = table["help"]["matches"]["strict"]["metrics"]
    print("strict", strict)
    out = dict(
        **inputs,
        initial=heads.digest(before),
        second=heads.digest(root / "second.json"),
        panels=panels,
        strict=strict,
        table=table,
    )
    src.write_record(root / "unigram.json", out)


def scale(cache, root, key, folder):
    cfg = setup()
    n = src.TOKENS[src.space(key)]
    x = {k: wide.data.totals(cache, root, k, src.space(key)) for k in src.FILES}
    hist = {k: v["all"] for k, v in x.items()}
    null = {k: v["random"] for k, v in x.items()}
    policy = root / "policy" / (key + ".json")
    info = read(policy)
    pair = src.matrices(cache, key, folder, None, False)
    for role in "sd":
        assert info["headers"][role]["sha256"] == src.digest(folder / f"{key}_{role}.matrix")
    a, d = matrix_of(pair, n)
    z = experiment(a, d, hist, null)
    print(key, {k: round(v["metrics"]["log"], 6) for k, v in z["matches"].items()}, flush=True)
    src.write_record(
        root / "unigram" / (key + ".json"), dict(**cfg, policy=src.digest(policy), model=key, **z)
    )


def combine(root):
    spec = setup()
    table = {}
    for key in src.POLICIES:
        z = read(root / "unigram" / (key + ".json"))
        assert z["model"] == key and z["policy"] == src.digest(root / "policy" / (key + ".json"))
        assert all(z[k] == v for k, v in spec.items())
        table[key] = z
    measures = sorted(table[src.FILES[0]]["matches"][src.FILES[0]]["metrics"])
    sets = dict(src.FAMILIES, all=src.FILES)
    panels = {k: square(table, ns, measures) for k, ns in sets.items()}
    primary = panels["all"]["statistics"]["log"]
    extra = table[src.EXTRA]["matches"]
    order = sorted(src.FILES, key=lambda f: -extra[f]["metrics"]["log"])
    print("additional", order)
    src.write_record(
        root / "unigram.json",
        dict(
            **spec,
            panels=panels,
            extra=order,
            sign_all=primary["positive"] == 10,
            retrieval_all=primary["row"]["first"] == 10,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("subject", choices=("tulu", "combine", *src.POLICIES))
    p.add_argument("--folder", type=Path)
    a = p.parse_args()
    if a.subject == "tulu":
        tulu(a.cache, a.root)
    elif a.subject == "combine":
        combine(a.root)
    else:
        scale(a.cache, a.root, a.subject, a.folder)
