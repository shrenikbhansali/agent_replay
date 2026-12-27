"""Predict assigned credit, holding both candidate strings and the prompt fixed."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

import duels as d
import exposure
import heads
import readout as prior

TAGS = d.TAGS
UF = ("mean", "overall")
MODES = ("tail", "all", "fork")
N = heads.N
D = heads.D
EPS = 1e-12


def inputs(cache, reference):
    if heads.digest(reference) != d.CENSUS:
        raise ValueError("Use the verified frozen report")
    audit = json.loads(reference.read_bytes())
    assert set(audit["models"]) == set(TAGS)
    hist = {}
    for k in ("base", *TAGS):
        p, meta = heads.location(cache, k)
        assert json.loads(meta.read_bytes()) == audit["heads"][k]
        assert heads.digest(p) == audit["heads"][k]["sha256"]
        if k != "base":
            hist[k], m = exposure.read(cache, k)
            assert m == audit["exposure"][k]
            hist[k] = hist[k]["all"]
    return hist


def frame(a, b, mode, mask=None):
    """Information here is invariant to swapping any subset of pair labels."""
    n = np.asarray(a + b)
    use = (np.arange(len(n)) >= 3) & (n > 0)
    if mode != "all":
        use &= (n >= 2) & (n <= 128)
    if mask is not None:
        use &= mask
    ix = np.flatnonzero(use)
    return ix, np.floor(np.log2(n[ix])).astype(int), n[ix]


def coordinates(a, b, mode, mask=None):
    ix, bins, n = frame(a, b, mode, mask)
    u = np.zeros(len(a))
    if len(ix):
        u[ix] = prior.unit(prior.center((a[ix] - b[ix]) / n, bins))
    return u


def influence(total, coef, mode, mask=None):
    """Token scores such that prefix-stripped signed occurrences add to the readout."""
    ix, bins, n = frame(total, np.zeros_like(total), mode, mask)
    v = np.zeros(len(total))
    if len(ix):
        v[ix] = prior.center(coef[ix].astype(float), bins) / n
    return v


def mul(cache, k, vec, transpose=False):
    # Vectors are columns. Never require a transformer forward pass.
    x = np.ascontiguousarray(vec, dtype="f")
    if transpose:
        assert x.shape[0] == N
        acc = np.zeros((D, x.shape[1]), float)
        for s, w in prior.chunks(cache, k, 1024):
            acc += w.T @ x[s]
    else:
        assert x.shape[0] == D
        acc = np.empty((N, x.shape[1]), dtype="f")
        for s, w in prior.chunks(cache, k, 1024):
            acc[s] = w @ x
    return acc


def units(x):
    return np.stack([prior.unit(col) for col in x.T], 1)


def calibration(cache, hist):
    out = {}
    for k in TAGS:
        seed = np.column_stack([coordinates(*hist[k][int(mode == "fork")], mode) for mode in MODES])
        for j, mode in enumerate(MODES):
            assert np.allclose(seed[:, j], prior.predictor(hist[k], mode)["w"], rtol=1e-11, atol=1e-12)
        out[k] = units(mul(cache, k, seed, True))
    return out


def prepare(cache, reference):
    """Tensor of label-independent projections for downstream held-out scoring.

    Entry (model, mode, calibrator) uses labels for that calibrator only.
    Evaluation MUST exclude the target file and evaluated model from the calibrator set.
    """
    hist = inputs(cache, reference)
    cal = calibration(cache, hist)
    a = np.column_stack([cal[m][:, i] for i, _ in enumerate(MODES) for m in TAGS])
    b = np.stack([mul(cache, k, a).T.reshape(len(MODES), len(TAGS), -1) for k in TAGS])
    return hist, cal, b


def direction(proj, cal, m, mode, exclude):
    skip = set(exclude) | {m}
    remain = [TAG for TAG in TAGS if TAG not in skip]
    j = MODES.index(mode)
    z = np.linalg.norm(np.sum([cal[k][:, j] for k in remain], axis=0))
    assert z > 0
    idx = np.array([TAGS.index(k) for k in remain])
    return np.sum(proj[TAGS.index(m), j, idx], axis=0, dtype=np.float64) / z


def value(h, f, v):
    i, t, s = f
    return np.bincount(i, weights=s * v[t], minlength=len(h["group"]))


def wins(a):
    return 0.5 + 0.5 * ((a > EPS).astype(float) - (a < -EPS).astype(float))


def stats(vals, group):
    if not len(vals):
        return dict(n=0)
    # Per comparison estimates, robust standard errors by prompt. Distinct
    # prompt means are also shown when questions appear more than once.
    n = len(vals)
    mean = float(np.mean(vals))
    k, x = np.unique(group, return_inverse=True)
    p = len(k)
    centered = np.bincount(x, weights=vals - mean)
    se = (p / (p - 1) * np.dot(centered, centered)) ** 0.5 / n if p > 1 else None
    return dict(
        n=n,
        prompts=p,
        value=mean,
        se=se,
        prompt_value=float(np.mean(np.bincount(x, weights=vals) / np.bincount(x))),
    )


def indicators(h):
    lens = h["length"]
    a, b = lens.T
    out = dict(
        all=np.ones(len(a), bool),
        near=(10 * np.abs(a - b) <= np.maximum(a, b)),
        equal=(a == b),
        left_long=a > b,
        left_short=a < b,
    )
    for k, v in h.items():
        if k.startswith("slice_"):
            out[k[6:]] = v
    return out


def describe(h, score, subsets=True):
    sub = indicators(h)
    if not subsets:
        sub = {"all": sub["all"]}
    out = {}
    x = wins(score)
    for k, sel in sub.items():
        g = h["group"][sel]
        marked = (x != 0.5) & sel
        out[k] = dict(
            accuracy=stats(x[sel], g),
            determined=stats(x[marked], h["group"][marked]),
            wins=int((x[sel] == 1).sum()),
            ties=int((x[sel] == 0.5).sum()),
            mean_score=float(score[sel].mean()) if sel.any() else None,
        )
    return out


def compare(h, x, y, full=True):
    a = wins(x) - wins(y)
    return {k: stats(a[v], h["group"][v]) for k, v in indicators(h).items() if full or k == "all"}


def baseline(h):
    return dict(
        longer=describe(h, h["length"][:, 0] - h["length"][:, 1]),
        identical_tail=int((np.diff(h["offset"]).reshape(-1, 2) == 0).all(1).sum()),
    )


def piece_groups(n):
    return np.asarray([d.half(d.TOKEN, i) for i in range(n)], dtype=np.int8)


def cross_design(h, f, pieces):
    """Construct training sums in each block. No prediction sees its evaluation-fold signs."""
    row, t, s = f
    n = len(pieces)
    count = np.bincount(t, minlength=n)
    weights = []
    for fold in (0, 1):
        keep = h["fold"][row] != fold
        # Conditional frequencies for the calibration side, no evaluation labels.
        a, b = [np.bincount(t[keep & (s == v)], minlength=n) for v in (1, -1)]
        for half in (0, 1):
            weights.append(coordinates(a, b, "tail", pieces != half))
    return np.column_stack(weights), count


def cross_predict(h, f, pieces, total, projections):
    out = np.zeros(len(h["group"]), float)
    for fold in (0, 1):
        eval_rows = h["fold"] == fold
        for half in (0, 1):
            v = influence(total, projections[:, fold * 2 + half], "tail", pieces == half)
            out[eval_rows] += value(h, f, v)[eval_rows]
    return out


def cross(cache, k, h, f):
    pieces = piece_groups(N)
    x, total = cross_design(h, f, pieces)
    direction = units(mul(cache, k, x, True))
    z = mul(cache, k, direction)
    y = cross_predict(h, f, pieces, total, z)
    return describe(h, y)


def focus(h, filekey, hist, cal, proj):
    out = {}
    for mode in MODES:
        f = d.features(h, mode == "fork")
        total = hist[int(mode == "fork")].sum(0)
        for variant in ("primary", "no_uf") if filekey in UF else ("primary",):
            exclude = tuple(UF) if variant == "no_uf" else (filekey,)
            cell = {}
            preds = {}
            for m in TAGS:
                z = direction(proj, cal, m, mode, exclude)
                coef = influence(total, z, mode)
                preds[m] = value(h, f, coef)
                cell[m] = describe(h, preds[m], filekey == m or mode == "tail")
            diff = {
                m: compare(h, preds[filekey], preds[m], full=mode == "tail")
                for m in TAGS
                if m != filekey
            }
            out[mode + "_" + variant] = dict(models=cell, paired=diff)
    return out


def run(cache, reference, full, crossed=True):
    start = time.monotonic()
    hist, cal, proj = prepare(cache, reference)
    print("directions prepared", round(time.monotonic() - start, 1), flush=True)
    rows = {}
    for k in TAGS:
        h, meta = d.read(cache, d.format_name(k, full))
        assert meta["source"]["exposure"] == d.exposure_digest(cache, k)
        record = dict(panel=meta, baselines=baseline(h))
        record["transfer"] = focus(h, k, hist[k], cal, proj)
        if crossed:
            record["disjoint"] = cross(cache, k, h, d.features(h))
        rows[k] = record
        print(
            k,
            record["transfer"]["tail_primary"]["models"][k]["all"]["accuracy"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    return dict(
        panels=rows,
        protocol=d.HYP,
        mode="full" if full else "preview",
        aggregate=d.CENSUS,
        analysis=heads.digest(Path(__file__)),
        crossed=crossed,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache", type=Path)
    arg.add_argument("reference", type=Path)
    arg.add_argument("report", type=Path)
    arg.add_argument("--check", action="store_true")
    arg.add_argument("--full", action="store_true")
    cfg = arg.parse_args()
    out = run(cfg.cache, cfg.reference, cfg.full)
    text = json.dumps(out, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    if cfg.check:
        prior.verify(json.loads(text), json.loads(cfg.report.read_bytes()))
    else:
        with cfg.report.open("x") as f:
            f.write(text)
