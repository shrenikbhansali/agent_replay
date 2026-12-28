"""Stratified contrasts on reused preference responses, conditioned on the fitted policies."""

import numpy as np
from .incidence_data import PANELS, GROUPS

DRAWS = 10000
STATS = ("gain", "raw", "per_gain", "per_raw", "margin")


def judge(logp, ref, length):
    assert (
        logp.ndim == 3
        and logp.shape[1:] == ref.shape == length.shape
        and ref.shape[1] == 2
    )
    assert np.all(length > 0) and np.isfinite(logp).all() and np.isfinite(ref).all()
    delta = lambda x: x[:, :, 0] - x[:, :, 1]
    win = lambda x: 0.5 + np.sign(x) * 0.5
    gain = logp - ref
    scaled = lambda x: x[:, :, 0] * length[:, 1] - x[:, :, 1] * length[:, 0]
    return np.stack(
        [
            win(delta(gain)),
            win(delta(logp)),
            win(scaled(gain)),
            win(scaled(logp)),
            delta(gain),
        ],
        axis=2,
    )


def table(logs, ref, length):
    y = {k: judge(x, ref, length) for k, x in logs.items()}
    y["natural_minus_votes"] = y["natural"] - y["votes"]
    y["natural_minus_h4"] = y["natural"] - y["h4"]
    y["votes_minus_natural"] = -y["natural_minus_votes"]
    y["base"] = judge(np.broadcast_to(ref, logs["natural"].shape), ref, length)
    return y


def boot(row, reps, rng):
    n = len(row)
    x = row.reshape(n, -1)
    result = []
    for j in range(0, reps, 100):
        counts = rng.multinomial(n, np.full(n, 1 / n), min(100, reps - j))
        result.append(counts.astype(float) @ x / n)
    return np.concatenate(result, 0).reshape((reps,) + row.shape[1:])


def report(keys, per, sims=None):
    r = per.mean(0)
    if sims is not None:
        ci = np.percentile(sims, [2.5, 97.5, 1.25, 98.75], axis=0)
    out = {}
    for j, k in enumerate(keys):
        out[k] = v = {}
        for c, label in enumerate(STATS):
            z = dict(point=float(r[j, c]), seed_values=per[:, j, c].tolist())
            if sims is not None:
                z.update(ci95=ci[:2, j, c].tolist(), ci975=ci[2:, j, c].tolist())
            v[label] = z
    return out


def contrast(vals, masks, keys, reps=0, seed=495103):
    """Disjoint groups. Reuse the same prompt weights for all models and seeds."""
    groups = list(masks)
    assert 1 <= len(groups) <= 2 and np.all(np.sum(list(masks.values()), axis=0) <= 1)
    rows = np.stack([vals[k] for k in keys], 2)
    rng = np.random.default_rng(seed)
    out = {}
    inside = []
    for k, mask in masks.items():
        if not mask.any():
            out[k] = dict(n=0)
            continue
        data = rows[:, mask]
        per = data.mean(1)
        sims = boot(data.mean(0), reps, rng) if reps else None
        out[k] = dict(n=int(mask.sum()), values=report(keys, per, sims))
        inside.append((per, sims))
    if len(inside) == 2:
        (a, b), (c, d) = inside
        out["contrast"] = report(keys, a - c, b - d if reps else None)
    return out


def analyze(vals, aux, intact, distinct, reps=DRAWS):
    task, which = aux["task"], aux["which"]
    tags, clean, seen = aux["tag"], aux["clean"], aux["seen"]
    n, h, v = which.T
    hist, common, hum = [task == PANELS.index(k) for k in PANELS]
    on = lambda k: hist & (tags == GROUPS.index(k))
    sizes = lambda z: dict(
        n=int(z.sum()),
        natural=int(n[z].sum()),
        h4=int(h[z].sum()),
        votes=int(v[z].sum()),
        intact=int(intact[z].sum()),
    )
    out = dict(draws=reps, counts={k: sizes(on(k)) for k in GROUPS})
    keys = ["natural", "h4", "votes", "natural_minus_votes", "base"]

    def exposure(k, ex, cats, n_boot=0):
        return contrast(vals, dict(included=k & ex, omitted=k & ~ex), cats, n_boot)

    main = on("winner") & clean & distinct & ~seen[:, 2]
    subset = main & intact
    result = exposure(main, n, keys, reps)
    info = result["contrast"]
    effect = lambda k: bool(
        info[k]["gain"]["ci975"][0] > 0 and min(info[k]["gain"]["seed_values"]) > 0
    )
    out["original"] = dict(
        main=result,
        passed=effect("natural"),
        control=effect("natural_minus_votes"),
        uncut=exposure(subset, n, keys, reps),
        winner=exposure(on("winner"), n, keys),
        same=exposure(on("same"), n, keys, reps),
        reversed=exposure(on("reverse"), n, keys),
        all=contrast(vals, {"all": hist}, keys),
    )
    comp = ["natural", "h4", "natural_minus_h4", "votes", "base"]

    def discord(m, r):
        return contrast(
            vals, dict(natural_only=m & n & ~h, h4_only=m & h & ~n), comp, r
        )

    diff = discord(common, reps)

    def supports(k):
        return diff[k]["values"]["natural_minus_h4"]["gain"]["ci95"]

    out["cross"] = dict(
        main=diff,
        uncut=discord(common & intact, reps),
        crossed=bool(supports("natural_only")[0] > 0 and supports("h4_only")[1] < 0),
        concordant=contrast(
            vals, dict(both=common & n & h, neither=common & ~n & ~h), comp
        ),
        earlier=discord(main, reps),
    )
    votes = ["votes", "natural", "votes_minus_natural", "h4", "base"]
    clean_h = hum & ~seen[:, 0] & ~seen[:, 1]
    out["human"] = dict(
        main=exposure(clean_h, v, votes, reps),
        all=exposure(hum, v, votes),
        uncut=exposure(clean_h & intact, v, votes, reps),
    )
    return out
