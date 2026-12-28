"""Exact finite contrasts and paired cluster resampling of deployed order."""

import numpy as np

FAMILIES = {
    "raw": ("F", "L"),
    "soft": ("SF", "SL"),
    "reverse": ("RF", "RL"),
    "drop": ("DF", "DL"),
    "next": ("NF", "NL"),
    "mild": ("MildF", "MildL"),
}


def reducers(cluster, draws=10000):
    groups, ids = np.unique(cluster, return_inverse=True)
    assert len(groups) > 1
    gen = np.random.default_rng(151100)
    k = len(groups)
    w = gen.multinomial(k, np.full(k, 1 / k), size=draws)
    w = np.vstack([np.ones(k), w])

    def average(y, mask=None):
        y = np.asarray(y, float)
        assert y.shape[-1] == len(ids)
        x = y.reshape((-1, len(ids)))
        if mask is not None:
            mask = np.asarray(mask, bool)
            assert mask.shape == ids.shape and mask.any()
            x = x[:, mask]
            index = ids[mask]
        else:
            index = ids
        totals = np.stack([np.bincount(index, weights=r, minlength=k) for r in x])
        size = w @ np.bincount(index, minlength=k)
        # A subgroup absent from a bootstrap draw has unidentified accuracy.
        z = (totals @ w.T) / np.where(size > 0, size, np.nan)
        return 100 * z.reshape(*y.shape[:-1], draws + 1)

    return average


def summary(y):
    assert y.ndim == 2 and np.isfinite(y[:, 0]).all()
    z = y.mean(0)
    draws = z[1:]
    valid = np.isfinite(draws)
    assert valid.any()
    q = np.percentile(draws[valid], [2.5 / 6, 2.5, 97.5, 100 - 2.5 / 6])
    return dict(
        point=float(z[0]),
        per_seed=y[:, 0].tolist(),
        valid=int(valid.sum()),
        ci95=q[1:3].tolist(),
        simultaneous6=q[[0, -1]].tolist(),
    )


def outcomes(scores, ok, signal, cluster, draws=10000):
    """Arrays indexed by training seed, order (solver 0 or 1 first), item."""
    metric = reducers(cluster, draws)
    success = ok.sum(0)
    conflict = success == 1
    x, y = ok
    winner0 = x.astype(bool)
    assert np.isin(ok, [0, 1]).all() and np.isin(signal, [0, 1]).all()
    assert conflict.any() and len(cluster) == ok.shape[1]
    groups = dict(
        zero=success == 0,
        one=conflict,
        two=success == 2,
        solver0_only=conflict & winner0,
        solver1_only=conflict & ~winner0,
    )
    groups = {k: v for k, v in groups.items() if v.any()}
    details = {}
    methods = {}
    for name, q in scores.items():
        assert q.ndim == 3 and q.shape[1:] == ok.shape and np.isin(q, [0, 1]).all()
        v = metric(q)
        first, second = v[:, 0], v[:, 1]
        centered = q.mean(1)
        # Passing-first and passing-last use the two orders of each same question.
        a, b = q.astype(float).transpose(1, 0, 2)
        order = (a - b) * np.where(winner0, 1, -1)
        details[name] = dict(
            front0=first,
            front1=second,
            mean=(first + second) / 2,
            worst=np.minimum(first, second),
            gap=metric(order, conflict),
            changes=metric(a != b),
            **{k: metric(centered, mask) for k, mask in groups.items()},
        )
        methods[name] = {k: summary(z) for k, z in details[name].items()}
    pooled = {}
    for f, (i, j) in FAMILIES.items():
        if i in details and j in details:
            pooled[f] = {k: (v + details[j][k]) / 2 for k, v in details[i].items()}
            pooled[f]["effect"] = (details[i]["gap"] - details[j]["gap"]) / 2
    assert {"raw", "soft"} <= set(pooled)
    if "Lottery" in details:
        pooled["lottery"] = details["Lottery"]
    base = pooled["raw"]
    contrasts = {}
    for name, row in pooled.items():
        values = {k: summary(v) for k, v in row.items()}
        if name != "raw":
            gains = {k: summary(row[k] - base[k]) for k in row if k != "effect"}
            if "effect" in row:
                gains.update(
                    removal=summary(base["effect"] - np.abs(row["effect"])),
                    majority=summary(base["effect"] / 2 - np.abs(row["effect"])),
                )
            if "lottery" in pooled and name != "lottery":
                gains.update(
                    vs_lottery={
                        k: summary(row[k] - pooled["lottery"][k])
                        for k in ("mean", "worst")
                    }
                )
            values.update(changes_vs_raw=gains)
        contrasts[name] = values

    # A visible check can break a tie if its result differs. If both signals
    # agree, keep the specified solver. No private grade is used for the choice.
    def fallback(a):
        return np.where(signal[1 - a] > signal[a], ok[1 - a], ok[a])

    constants = dict(
        solver0=x,
        solver1=y,
        visible0=fallback(0),
        visible1=fallback(1),
        coverage=success > 0,
    )
    bench = {k: summary(metric(v[None, :])) for k, v in constants.items()}
    return dict(
        n=len(cluster),
        groups=len(set(cluster)),
        draws=draws,
        support={k: int(v.sum()) for k, v in groups.items()},
        methods=methods,
        contrasts=contrasts,
        baselines=bench,
        best_single=max(bench["solver0"]["point"], bench["solver1"]["point"]),
    )


def decisions(analysis):
    """All lower bounds are in points. Positive practice claims require full seeds."""

    def good(z, floor=0):
        return bool(
            len(z["per_seed"]) == 3
            and z["simultaneous6"][0] > floor
            and z["valid"] == analysis["draws"]
        )

    out = {}
    for method in ("soft", "drop"):
        if method not in analysis["contrasts"]:
            continue
        x = analysis["contrasts"][method]["changes_vs_raw"]
        raw = analysis["contrasts"]["raw"]["effect"]
        used = (
            good(x["worst"])
            and good(x["mean"], -1.0)
            and min(x["worst"]["per_seed"]) > 0
        )
        lottery = x.get("vs_lottery")
        out[method] = dict(
            removes_most=good(raw) and good(x["majority"]),
            practical=used,
            beats_lottery=None
            if lottery is None
            else used and good(lottery["worst"]) and good(lottery["mean"], -1.0),
        )
    return out
