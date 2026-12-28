"""Test-score identities, block-level uncertainty and assignment checks."""

import numpy as np

from . import pairing_design as design

DRAWS = 10000
VIEWS = ("gain", "raw", "per_token_gain", "per_token_raw")
ENDPOINTS = (
    "D1",
    "D2",
    "swing",
    "BC_advantage",
    "AD_advantage",
    "BC_margin",
    "gap_center",
)


def win(a, b):
    return (np.sign(a - b) + 1.0) * 0.5


def score(s):
    """Compute both matchings directly, then verify via the two other edges."""
    assert s.shape[-1] == 4 and np.isfinite(s).all()
    a, b, c, d = np.moveaxis(s, -1, 0)
    margin_plus = ((a - c) + (b - d)) / 2
    margin_minus = ((a - b) + (c - d)) / 2
    np.testing.assert_allclose(margin_plus - margin_minus, b - c, atol=1e-8, rtol=1e-10)
    np.testing.assert_allclose(margin_plus + margin_minus, a - d, atol=1e-8, rtol=1e-10)
    plus = (win(a, c) + win(b, d)) / 2
    minus = (win(a, b) + win(c, d)) / 2

    def count(x):
        return ((np.minimum(b, c) < x) & (x < np.maximum(b, c))).astype(float) + (
            ((b == x) ^ (c == x)).astype(float) * 0.5
        )

    crossings = count(a) + count(d)
    assert np.array_equal(plus - minus, np.sign(b - c) * crossings / 2)
    # An exact A=D tie may coexist with nonzero crossings.
    return dict(
        favored=100 * plus,
        adverse=100 * minus,
        uplift=margin_plus,
        adverse_margin=margin_minus,
        BC=100 * win(b, c),
        AD=100 * win(a, d),
        BC_margin=b - c,
        AD_margin=a - d,
        outside=100.0 * (crossings == 0),
        one=100.0 * (crossings == 1),
        both=100.0 * (crossings == 2),
        tied_edge=100.0 * ((a == b) | (a == c) | (b == d) | (c == d)),
        middle_tie=100.0 * (b == c),
        crossing_contrast=(plus - minus) * 100,
    )


def observations(values, block, coin):
    """Each matrix below is paired seed by question. Average within block at the end."""
    assert values.ndim == 4 and values.shape[1] == 2 and values.shape[3] == 4
    z = design.planes(block, coin).ravel()
    assert np.array_equal(z[::2], -z[1::2])
    n = len(z)
    where = block.ravel()
    assert (
        len(np.unique(where)) == n
        and where.min() >= 0
        and where.max() < values.shape[2]
    )
    per = [score(values[:, j, where]) for j in range(2)]
    x, y = per
    result = {}
    yes = z > 0
    for who, item in zip(("X", "Y"), per, strict=True):
        result[who + "1"] = np.where(yes, item["favored"], item["adverse"])
        result[who + "2"] = np.where(yes, item["adverse"], item["favored"])
        for k in ("outside", "one", "both", "tied_edge", "middle_tie", "BC", "AD"):
            result[who + "_" + k] = item[k]
    for k in ("1", "2"):
        result["D" + k] = result["X" + k] - result["Y" + k]
    result["gap_center"] = (result["D1"] + result["D2"]) / 2
    result["swing"] = result["D1"] - result["D2"]
    assert np.array_equal(
        result["swing"], z * (x["crossing_contrast"] - y["crossing_contrast"])
    )
    for key, alias in [
        ("BC", "BC_advantage"),
        ("AD", "AD_advantage"),
        ("BC_margin", "BC_margin"),
        ("AD_margin", "AD_margin"),
        ("favored", "gain_plus"),
        ("adverse", "gain_minus"),
    ]:
        result[alias] = z * (x[key] - y[key])
    assert np.array_equal(result["swing"], result["gain_plus"] - result["gain_minus"])
    for label, mask in (("exposed", yes), ("other", ~yes)):
        for k in ("BC", "AD", "favored", "adverse", "outside", "crossing_contrast"):
            result[label + "_" + k] = np.where(mask, x[k], y[k])
    for tag, assigned in (("1", yes), ("2", ~yes)):

        def margin(m):
            return np.where(assigned, m["uplift"], m["adverse_margin"])

        result["margin_D" + tag] = margin(x) - margin(y)
    np.testing.assert_allclose(
        result["margin_D1"] - result["margin_D2"],
        result["BC_margin"],
        atol=1e-8,
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        result["margin_D1"] + result["margin_D2"],
        x["AD_margin"] - y["AD_margin"],
        atol=1e-8,
        rtol=1e-10,
    )
    return {
        k: v.reshape(len(values), len(block), 2).mean(axis=2) for k, v in result.items()
    }


def bootstrap(records, reps, seed):
    """Resample matching blocks and paired seeds. Same draws on the two model families."""
    keys = ENDPOINTS
    y = np.stack([records[k] for k in keys], axis=-1)
    s, m, p = y.shape
    rng = np.random.default_rng(seed)
    sims = []
    for start in range(0, reps, 128):
        size = min(128, reps - start)
        weight = rng.multinomial(m, np.full(m, 1 / m), size=size)
        per = (weight.astype(float) @ y.transpose(1, 0, 2).reshape(m, s * p)).reshape(
            size, s, p
        ) / m
        seeds = rng.multinomial(s, np.full(s, 1 / s), size=size)
        sims.append((per * seeds[:, :, None]).sum(1) / s)
    bounds = np.percentile(
        np.vstack(sims),
        [2.5, 97.5, 0.625, 99.375, 0.3125, 99.6875],
        axis=0,
    )
    return {
        k: dict(
            ci95=bounds[:2, j].tolist(),
            ci9875=bounds[2:4, j].tolist(),
            ci99375=bounds[4:, j].tolist(),
        )
        for j, k in enumerate(keys)
    }


def sharp_null(values, draws, seed):
    """Flipping a block reverses the oriented contrast on both of its questions."""
    obs = values.mean(axis=0)
    n = len(obs)
    actual = abs(obs.sum())
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, draws, 256):
        flips = (
            rng.integers(2, size=(min(draws - start, 256), n), dtype=np.int8) * 2 - 1
        )
        count += int((np.abs(flips.astype(float) @ obs) >= actual - 1e-9).sum())
    return dict(
        draws=draws, extreme=count, p_two_sided=(count + 1) / (draws + 1), seed=seed
    )


def summarize(values, group, reps=0, seed=3141):
    block, coin = group
    if not len(block):
        return dict(n=0)
    records = observations(values, block, coin)
    summaries = {}
    for k, v in records.items():
        summaries[k] = dict(point=float(v.mean()), per_seed=v.mean(axis=1).tolist())
    if reps:
        for k, interval in bootstrap(records, reps, seed).items():
            summaries[k].update(interval)
    positive = records["D1"].mean(1) > 0
    negative = records["D2"].mean(1) < 0
    result = dict(
        n=block.size,
        blocks=len(block),
        seeds=len(values),
        summaries=summaries,
        positive_direction=bool(summaries["swing"]["point"] > 0),
        reversal=bool(summaries["D1"]["point"] > 0 > summaries["D2"]["point"]),
        seeds_reversing=int((positive & negative).sum()),
        seeds_opposite=int(
            ((records["D1"].mean(1) < 0) & (records["D2"].mean(1) > 0)).sum()
        ),
    )
    if reps:
        result.update(
            primary_clear=bool(summaries["swing"]["ci9875"][0] > 0),
            reversal_clear=bool(
                summaries["D1"]["ci99375"][0] > 0 > summaries["D2"]["ci99375"][1]
            ),
            randomization=sharp_null(records["swing"], reps, seed + 701),
        )
    return result


def analyze(scores, ref, length, panels, task, reps=DRAWS):
    """Scores are seed x arm x epoch x prompt x four answers in benchmark order."""
    assert scores.ndim == 5 and scores.shape[1:3] == (2, 2)
    assert scores.shape[-2:] == ref.shape == length.shape and length.min() > 0
    assert ref.shape[1] == 4
    views = dict(
        gain=scores - ref,
        raw=scores,
        per_token_gain=(scores - ref) / length,
        per_token_raw=scores / length,
    )
    assert tuple(views) == VIEWS
    result = {}
    for key, x in views.items():
        rows = {}
        for i, name in enumerate(("one", "two")):
            if i == 0 and key != "gain":
                continue
            g = {}
            for mode, panel in panels.items():
                if key != "gain" and mode != "assigned":
                    continue
                reps_here = reps if key == "gain" and i == 1 else 0
                g[mode] = summarize(
                    x[:, :, i], panel, reps_here, 7153 + design.TASKS.index(task)
                )
            rows[name] = g
        result[key] = rows
    return result
