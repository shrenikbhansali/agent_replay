"""Freeze an unseen-priority forecast and compare it to cheaper alternatives."""

import argparse
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import ROOT
from . import uf_design as d
from . import uf_bank as b
from . import uf_checks as check
from . import uf_contrast as c

PRE = "b3208e2e8a73b8d30ce6f5316dc1245f037ffd3099b80fc4e69535ef2eb9852a"
NEW = (8, 9, 10)
METHODS = ("zero", "common", "additive", "projection")
SEED = d.SEEDS[0]


def verify():
    assert sha256_file(ROOT / "prereg/v4_order_forecast.md") == PRE
    assert sha256_file(d.LOCK) == b.FROZEN


def forecast(y):
    assert y.shape == (7, 28) and np.isfinite(y).all()
    m = c.coefficients(c.FULL)
    z = c.coefficients(NEW)
    coef = z @ m.T / 8
    np.testing.assert_allclose(coef @ m, z)
    a, k = np.array(c.E).T

    def additive(x):
        eye = np.eye(8)
        return (x[:, a, None] * eye[a] - x[:, k, None] * eye[k]).reshape(-1, 8)

    A = additive(m)
    B = additive(z)
    scalar = A.sum(1) / 2
    beta = float(scalar @ y.ravel() / (scalar @ scalar))
    params, _, rank, _ = np.linalg.lstsq(A, y.ravel(), rcond=None)
    assert rank == 8
    predictions = dict(
        zero=np.zeros((3, 28)),
        common=beta * (B.sum(1) / 2).reshape(3, 28),
        additive=(B @ params).reshape(3, 28),
        projection=coef @ y,
    )
    return dict(
        estimates={k: v.tolist() for k, v in predictions.items()},
        calibration=y.tolist(),
        weights=coef.tolist(),
        common=beta,
        per_source=params.tolist(),
    )


def orient(meta, y):
    assert y.shape[1] == len(meta["x"])
    return y * np.where(meta["x"] < meta["y"], 1, -1)


def panel(meta, values, mask):
    changes = orient(meta, values[:, 0] - values[:, 1])
    prompts, ids = np.unique(meta["group"][mask], return_inverse=True)
    edge = meta["edge"][mask]
    z = np.zeros((len(prompts), 28, 1 + len(changes)))
    np.add.at(z[:, :, 0], (ids, edge), 1)
    for j, row in enumerate(changes):
        np.add.at(z[:, :, j + 1], (ids, edge), row[mask])
    if meta["task"] == "alpaca":
        assert np.all(z[:, :, 0] == 1)
    assert (z[:, :, 0].sum(0) > 0).all()
    return z


def collapse(table):
    qty = table[..., 0]
    n = qty.sum(-1, keepdims=True)
    assert (n > 0).all()
    z = table[..., 1:] / np.maximum(qty[..., None], 1)
    return z.swapaxes(-1, -2), qty / n


def select(t, meta, calibration):
    cal, test = d.calibration()
    assert [len(cal), len(test)] == [397, 398] and not set(cal) & set(test)
    assert hx([cal, test]) == load_json(d.LOCK)["split"]
    if t == "arena":
        assert not calibration and not set(meta["group"]) & set(cal)
        return np.ones(len(meta["group"]), bool)
    assert t == "alpaca"
    return np.isin(meta["group"], cal if calibration else test)


def freeze(reader, certify):
    verify()
    path = b.PUBLIC / reader / "forecast.json"
    if not path.is_file():
        # Never produce a first prediction after any reserved fit has started.
        for k in NEW:
            for sign in (1, -1):
                assert not check.net.resolve(reader, "bridge", k, sign, SEED).exists()
    ctx = check.common(reader, certify)
    train = np.stack([check.paired(ctx, "bridge", k, SEED) for k in c.FULL])
    meta = c.frame(ctx, "alpaca")
    full = select("alpaca", meta, True)
    wins = c.value(meta, train)["reward"]
    table = panel(meta, wins, full)
    means, weight = collapse(table.sum(0))
    assert len(table) == 397
    np.testing.assert_allclose(weight, np.ones(28) / 28)
    record = dict(
        reader=reader,
        design=b.FROZEN,
        protocol=PRE,
        seed=SEED,
        held=d.CUTS[7:],
        keys=d.CUTS[:7],
        roster=list(d.G),
        order=[c.name(j) for j in range(28)],
        forecast=forecast(means),
        receipts=ctx["receipts"],
        split=load_json(d.LOCK)["split"],
        analysis=sha256_file(__file__),
        contrast=sha256_file(c.__file__),
        complete=True,
    )
    if path.is_file():
        assert load_json(path) == record
    else:
        save_json(path, record)
    print("frozen", reader, sha256_file(path), flush=True)
    return record


def rho(a, bv):
    def centered(x):
        left = x[:, None]
        right = x[None, :]
        r = ((right < left) + 0.5 * (left == right)).sum(1)
        return r - r.mean()

    x, y = centered(a), centered(bv)
    den = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / den) if den > 0 else None


def loss(table, estimated):
    """Rows are bootstrap draws. Compare all policies against the same outcomes."""
    y, w = collapse(table)
    assert estimated.shape == (4, 3, 28) and y.shape[-2:] == (3, 28)
    return (np.abs(y[:, None] - estimated) * w[:, None, None, :]).sum(-1)


def assess(table, forecasts, draws=c.DRAWS):
    estimated = np.array([forecasts[m] for m in METHODS])
    point = loss(table.sum(0, keepdims=True), estimated)[0]
    y, weights = collapse(table.sum(0))
    errors = {}
    rng = np.random.default_rng(143112)
    n = len(table)
    outs = []
    for start in range(0, draws, 128):
        ct = rng.multinomial(n, np.full(n, 1 / n), size=min(draws - start, 128)).astype(float)
        sample = (ct @ table.reshape(n, -1)).reshape(len(ct), 28, -1)
        outs.append(loss(sample, estimated).mean(2))
    bootstrap = np.concatenate(outs, 0)
    interval = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
    acc = (weights * (1 + np.sign(y) * np.sign(estimated)) * 0.5).sum(-1)
    for i, m in enumerate(METHODS):
        ranks = [rho(obs, pred) for obs, pred in zip(y, estimated[i], strict=True)]
        valid = [v for v in ranks if v is not None]
        errors[m] = dict(
            mae=float(point[i].mean()),
            ci95=interval(bootstrap[:, i]),
            by_partition=point[i].tolist(),
            rank=ranks,
            mean_rank=float(np.mean(valid)) if valid else None,
            sign=float(acc[i].mean()),
            sign_by_partition=acc[i].tolist(),
        )
    best = min(METHODS[:-1], key=lambda label: errors[label]["mae"])
    advantage = errors[best]["mae"] - errors["projection"]["mae"]
    ci = interval(bootstrap[:, :3].min(1) - bootstrap[:, 3])
    return dict(
        errors=errors,
        observed=y.tolist(),
        prompts=n,
        weights=weights.tolist(),
        draws=draws,
        best_simple=best,
        improvement=advantage,
        ci95=ci,
        positive=advantage > 0,
        resolved=ci[0] > 0,
    )


def score(reader, certify):
    verify()
    forecast_path = b.PUBLIC / reader / "forecast.json"
    assert forecast_path.is_file()
    frozen = freeze(reader, certify)
    ctx = check.common(reader, certify)
    vals = np.stack([check.paired(ctx, "bridge", k, SEED) for k in NEW])
    out = {}
    for t in ("alpaca", "arena"):
        meta = c.frame(ctx, t)
        choose = select(t, meta, False)
        y = c.value(meta, vals)["reward"]
        res = assess(panel(meta, y, choose), frozen["forecast"]["estimates"])
        out[t] = res
        print(t, res["errors"], "gap", res["improvement"], res["ci95"], flush=True)
    rec = dict(
        reader=reader,
        design=b.FROZEN,
        protocol=PRE,
        forecast=sha256_file(forecast_path),
        panels=out,
        receipts=ctx["receipts"],
        analysis=sha256_file(__file__),
        positive=all(z["positive"] for z in out.values()),
        resolved=all(z["resolved"] for z in out.values()),
    )
    save_json(b.PUBLIC / reader / "forecast_results.json", rec, overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["freeze", "score"])
    p.add_argument("reader", choices=d.MODELS)
    p.add_argument("--check", action="store_true")
    q = p.parse_args()
    (freeze if q.mode == "freeze" else score)(q.reader, q.check)
