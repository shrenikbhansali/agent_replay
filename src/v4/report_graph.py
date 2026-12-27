"""Estimate absolute logit forecast errors across source pairs, prompts and fits."""

import argparse
import numpy as np
from tiebench import save_json, load_json, sha256_file
from . import REPORT
from . import uf_graph_forecast as f, uf_design as d
from . import uf_checks as check, uf_contrast as c, report_external_rank as external
from . import uf_bank as bank

LOCKED = "43f361ce162221d076f2231abced78dc913ed2da0098da3e0016794dde60d9f3"
MAIN = ["zero", "exposure", "degree", "linear", "graph", "cal_exposure", "cal_graph"]


def collapse(ids, groups, y, k):
    """y seed x assignment x row. Canonical positive orientation toward lower ID."""
    assert y.shape[2] == len(ids) == len(groups) and ids.shape == (len(groups), 2)
    assert ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < k
    assert (ids[:, 0] != ids[:, 1]).all() and np.isfinite(y).all()
    sign = np.where(ids[:, 0] < ids[:, 1], 1.0, -1.0)
    pos = y * sign[None, None, :]
    endpoints, inv = np.unique(np.sort(ids, axis=1), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    rows, ix = np.unique(groups, return_inverse=True)
    j = ix.reshape(-1) * len(endpoints) + inv

    def agg(w):
        return np.bincount(j, weights=w, minlength=len(rows) * len(endpoints)).reshape(len(rows), -1)

    freq = agg(np.ones(len(j)))
    values = np.array([[agg(a) for a in z] for z in pos])
    assert np.array_equal(freq.sum(0), np.bincount(inv))
    return endpoints, inv, pos, freq, values


def errors(count, sums, pred):
    """Mean absolute error on source-pair means, then average over assignments."""
    assert sums.shape == (len(count), pred.shape[1], pred.shape[2])
    weight = count / count.sum(1, keepdims=True)
    target = np.divide(sums, count[:, None, :], where=count[:, None, :] > 0, out=np.zeros_like(sums))
    diff = pred[None, :, :, :] - target[:, None, :, :]
    per_rule = (weight[:, None, None, :] * np.abs(diff)).sum(-1)
    return per_rule.mean(-1), target


def sample(counts, values, pred, draws):
    """Resample prompt groups across all source comparisons and rules."""
    rng = np.random.default_rng(143542)
    seeds, rules, q, p = values.shape
    y = values.transpose(2, 0, 1, 3).reshape(q, -1).copy()
    chunks = []
    uniform = np.full(q, 1.0 / q)
    for i in range(0, draws, 96):
        m = min(draws - i, 96)
        weights = rng.multinomial(q, uniform, size=m).astype(float)
        seed = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=m) / seeds
        n = weights @ counts
        num = (weights @ y).reshape(m, seeds, rules, p)
        out = np.einsum("bs,bsrp->brp", seed, num)
        chunks.append(errors(n, out, pred)[0])
    return np.vstack(chunks)


def score(ids, groups, y, candidates, draws=10000):
    """All forecasts are deterministic functions of the two endpoint indices."""
    keys = list(candidates)
    assert all(k in keys for k in MAIN)
    k = candidates["zero"].shape[-1]
    edges, ix, oriented, counts, values = collapse(ids, groups, y, k)
    a, b = edges.T
    pred = np.stack([candidates[key][:, a] - candidates[key][:, b] for key in keys])
    assert pred.shape == (len(keys), y.shape[1], len(edges))
    assert np.isfinite(pred).all()
    n = counts.sum(0)
    w = n / n.sum()
    rates, target = errors(n[None], values.sum(2).mean(0)[None], pred)
    actual = target[0]
    mse = ((pred - actual) ** 2 * w).sum(2).mean(1)
    base = mse[keys.index("zero")]
    assert base > 0
    agree = 50 + 50 * ((np.sign(pred) * np.sign(actual)) * w).sum(2).mean(1)
    raw = np.mean(np.abs(pred[:, :, ix] - oriented.mean(axis=0)), axis=(1, 2))
    resamples = sample(counts, values, pred, draws)
    assert resamples.shape == (draws, len(keys))

    def ci(v):
        return np.percentile(v, [2.5, 97.5]).tolist()

    result = {}
    rule = np.sum(w * np.abs(pred - actual), axis=-1)
    for j, key in enumerate(keys):
        result[key] = dict(
            mae=float(rates[0, j]),
            ci95=ci(resamples[:, j]),
            sign=float(agree[j]),
            relative=float(1 - mse[j] / base),
            example=float(raw[j]),
            by_assignment=rule[j].tolist(),
        )
    gap = {}
    for label, other in [
        ("zero", ["zero"]),
        ("simple", ["exposure", "degree", "linear"]),
        ("exposure", ["exposure"]),
        ("linear", ["linear"]),
        ("cal_simple", ["cal_exposure", "cal_degree", "cal_linear"]),
    ]:
        ix = [keys.index(name) for name in other]
        x = keys.index("cal_graph" if label == "cal_simple" else "graph")
        delta = float(rates[0, ix].min() - rates[0, x])
        gap[label] = dict(point=delta, ci95=ci(resamples[:, ix].min(1) - resamples[:, x]))
    return dict(
        groups=counts.shape[0],
        n=len(groups),
        seeds=len(values),
        rules=len(candidates["zero"]),
        edges=edges.tolist(),
        counts=n.astype(int).tolist(),
        actual=actual.tolist(),
        draws=draws,
        metrics=result,
        gain=gap,
    )


def emit(table, roster, banks, task, ids, groups, y):
    data = [f.predictions(name, roster) for name in banks]
    candidates = {k: np.stack([z[k] for z in data]) for k in data[0]}
    rec = score(ids, groups, y, candidates)
    print(
        task,
        rec["n"],
        [(k, round(rec["metrics"][k]["mae"], 4)) for k in MAIN],
        rec["gain"]["simple"],
        flush=True,
    )
    table[task] = dict(roster=roster, bank=banks, **rec)


def ids_for(rows, roster):
    return (
        np.array([[roster.index(x) for x in z["models"]] for z in rows]),
        np.array([z["group"] for z in rows]),
    )


def historical():
    core = load_json(f.RANK)["results"]["core"]
    table = {}
    for task in ("strict", "ties"):
        ids, y, groups = f.historical(task, core["roster"])
        emit(table, core["roster"], ["archive"], task, ids, groups, y[:, None, :])
    return table, dict(archive=f.h.E15)


def natural(reader, n):
    core = load_json(f.RANK)["results"]["core"]["roster"]
    table = {}
    if reader == "zs":
        panels, checks = external.legacy(n, False)
        key = "archive"
    else:
        ctx = check.common(reader, False)
        scores = np.stack([check.paired(ctx, "natural", 0, s) for s in d.SEEDS[:n]])
        panels = {}
        for task in d.TASKS:
            ids = check.frame(ctx, task)[0]
            if task in ("strict", "ties"):
                rows = d.origin.read()[task]
                g = f.h.load_pairs(task)[2]
                ix = [
                    i for i, z in enumerate(rows) if z["unique"] and all(x in core for x in z["models"])
                ]
                records = [dict(models=rows[i]["models"], group=g[i]) for i in ix]
                ids = ids[ix]
            else:
                records = d.banks.load_frame(task, "pairs")
            lp = scores[..., ctx["indices"][task]]
            panels[task] = dict(
                ids=ids, rows=records, values=dict(released=lp[:, 0], reversed=lp[:, 1])
            )
        checks = ctx["receipts"]
        key = "natural_0"
    for task, panel in panels.items():
        roster = sorted({g for z in panel["rows"] for g in z["models"]})
        ids, groups = ids_for(panel["rows"], roster)
        assert len(roster) == dict(arena=9, alpaca=11, strict=16, ties=16)[task]
        lp = panel["values"]
        y = c.diff(lp["released"] - lp["reversed"], panel["ids"]) * f.h.BETA
        emit(table, roster, [key], task, ids, groups, y[:, None, :])
    return table, checks


def bridge(reader, mode):
    assert reader in d.MODELS
    rules = {"one": [1], "bridge": list(range(1, 8)), "unseen": [8, 9, 10]}[mode]
    if mode == "unseen":
        assert (bank.PUBLIC / reader / "forecast_results.json").exists()
    ctx = check.common(reader, False)
    paired = np.stack([check.paired(ctx, "bridge", r, d.SEEDS[0]) for r in rules])
    out = {}
    for t in d.TASKS:
        meta = c.frame(ctx, t)
        ids = np.stack([meta["x"], meta["y"]], axis=1)
        v = c.value(meta, paired)["logit"]
        y = v[:, 0] - v[:, 1]
        emit(out, d.G, ["bridge_" + str(r) for r in rules], t, ids, meta["group"], y[None])
    return out, ctx["receipts"]


def run(reader, mode, n):
    assert sha256_file(f.LOCK) == LOCKED
    if mode == "archive":
        assert reader == "zs" and n == 3
        out, checks = historical()
    elif mode == "natural":
        out, checks = natural(reader, n)
    else:
        assert n == 1
        out, checks = bridge(reader, mode)
    rec = dict(
        reader=reader,
        mode=mode,
        lock=LOCKED,
        source=sha256_file(__file__),
        n=n,
        checks=checks,
        panels=out,
    )
    dest = REPORT / "hidden/graph_test" / f"{reader}_{mode}_{n}.json"
    if dest.is_file():
        assert rec == load_json(dest)
    else:
        print(save_json(dest, rec))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=["zs", *d.MODELS])
    p.add_argument("mode", choices=["archive", "natural", "one", "bridge", "unseen"])
    p.add_argument("--n", type=int, choices=[1, 2, 3])
    opts = p.parse_args()
    run(opts.reader, opts.mode, opts.n or (3 if opts.mode in ["archive", "natural"] else 1))
