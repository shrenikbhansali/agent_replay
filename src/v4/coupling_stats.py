"""Pair assignment recovery and conditional tests. All accuracy units are percent."""

import numpy as np
from . import fallback_stats as fs, uf_network as nn

VIEWS = ("gain", "raw", "per_gain", "per_raw", "base")
DRAWS = 10000


def scores(v):
    # Last dimension descending by published grade. Do not sort by the model.
    assert v.ndim == 4 and v.shape[1] == 2 and v.shape[-1] == 4
    a, b, c, d = v.transpose(3, 0, 1, 2)
    u, v0 = a - b, c - d
    dec = np.sign(u) * np.sign(v0)
    dist = np.stack([a - c, b - d, a - d, b - c])
    np.testing.assert_allclose(
        dist[:2].sum(0), dist[2:].sum(0), rtol=1.0e-12, atol=1.0e-9
    )
    obj = np.logaddexp(0.0, -nn.BETA * dist)
    ll = obj[2:].mean(0) - obj[:2].mean(0)
    robust = np.abs(ll) > 1.0e-11
    assert np.array_equal(dec[robust], np.sign(ll[robust]))
    # If the exact score is a tie both softplus sums are equal mathematically.
    assert np.max(np.abs(ll[dec == 0]), initial=0.0) < 1.0e-10
    ac = fs.sr.dec(dist) * 100
    cols = {"M": ac[:2].mean(0), "N": ac[2:].mean(0), "MN": ac.mean(0)}
    for i, j in fs.sr.PAIRS:
        cols["ABCD"[i] + "ABCD"[j]] = 100.0 * fs.sr.dec(v[..., i] - v[..., j])
    for k, name in enumerate(("top", "fallback")):
        subset = v[..., k:]
        top = subset == subset.max(-1, keepdims=True)
        cols[name] = top[..., 0] * 100.0 / top.sum(-1)
        cols[name + "_tv"] = (
            np.abs(np.diff(top / top.sum(-1, keepdims=True), axis=1)).sum(-1)[:, 0]
            * 50.0
        )
    return dict(signal=dec, loss=ll, u=np.sign(u), v=np.sign(v0), metrics=cols)


def sharp(x, blocks, draws=DRAWS, seed=15321):
    """MC and exact tails under joint reassignment of each unordered two-prompt block."""
    assert blocks.shape == (x.shape[0], x.shape[1] // 2, 2)
    assert (np.sort(blocks.reshape(len(x), -1), axis=1) == np.arange(x.shape[1])).all()
    unit = x / 25.0
    assert np.array_equal(unit, np.round(unit))
    signed = np.concatenate(
        [z[pair].sum(1) for z, pair in zip(unit.astype(int), blocks, strict=True)]
    )
    observed = abs(int(signed.sum()))
    assert (np.abs(signed) <= 4).all()
    pmf = np.ones(1)
    for w in np.abs(signed[signed != 0]):
        q = np.zeros(2 * w + 1)
        q[-1] = q[0] = 0.5
        pmf = np.convolve(pmf, q)
    exact = float(pmf[abs(np.arange(len(pmf)) - len(pmf) // 2) >= observed].sum())
    assert abs(pmf.sum() - 1.0) < 1.0e-11
    rng = np.random.default_rng(seed)
    hits = 0
    for n in range(0, draws, 128):
        coin = rng.integers(0, 2, (min(draws - n, 128), len(signed)), dtype=np.int8)
        hits += int((np.abs((coin * 2 - 1) @ signed) >= observed).sum())
    return dict(
        reps=draws,
        pairs=len(signed),
        effective=int((signed != 0).sum()),
        extreme=hits,
        p=(hits + 1) / (draws + 1),
        exact=exact,
    )


def holm(p):
    a = np.asarray(p)
    assert a.ndim == 1 and ((a >= 0) & (a <= 1)).all()
    order = np.argsort(a)
    result = np.empty(len(p))
    result[order] = np.minimum(
        1.0, np.maximum.accumulate(a[order] * np.arange(len(p), 0, -1))
    )
    return result.tolist()


def summary(cols):
    out = {}
    for key, v in cols.items():
        assert v.ndim == 2 and v.shape[1] > 0 and np.isfinite(v).all()
        out[key] = dict(mean=float(v.mean()), by_seed=v.mean(1).tolist())
    return out


def decode(matrix, sign):
    assert np.isin(sign, [-1, 1]).all()
    return 50.0 + 25.0 * sign * (matrix[:, 0] - matrix[:, 1])


def partition(z, active, train):
    out = {}
    mask = slice(None, train) if active else slice(train, None)
    for k, y in z.items():
        if y.ndim == 2:
            out[k] = y[:, mask]
        else:
            x1, x2 = y[:, 0, mask], y[:, 1, mask]
            out[k] = (x1 + x2) / 2.0
            out[k + "_x"] = x1
            out[k + "_y"] = x2
            out[k + "_disagreement"] = np.abs(x1 - x2)
    m = out["M_x"].mean(1) - out["M_y"].mean(1)
    n = out["N_x"].mean(1) - out["N_y"].mean(1)
    out0 = summary(out)
    out0["rank"] = dict(
        M=m.tolist(),
        N=n.tolist(),
        flip=((m * n) < -1.0e-12).tolist(),
        flip_average=bool(m.mean() * n.mean() < -1.0e-12),
    )
    return out0


def one(table, designs, is_primary, draws):
    sig = np.stack([v["assigned"] * 2 - 1 for v in designs])
    fake = np.stack([v["placebo"] * 2 - 1 for v in designs])
    link = np.stack([v["pairs"] for v in designs])
    assert np.all(
        np.take_along_axis(sig, link.reshape(len(sig), -1), axis=1)
        .reshape(link.shape)
        .sum(2)
        == 0
    )
    n = sig.shape[1]
    shared = np.ones_like(sig, dtype=bool)
    for i, v in enumerate(designs):
        shared[i, v["steps"][0]] = False
    rec = scores(table)
    train = lambda k: rec[k][:, :, :n]
    s = train("signal")
    agree = decode(s, sig)
    l = train("loss")
    m = rec["metrics"]["M"][:, :, :n]
    alt = rec["metrics"]["N"][:, :, :n]
    taught = np.where(sig[:, None, :] == np.array([1, -1])[None, :, None], m, alt)
    benefit = (taught - (m + alt - taught)).mean(1)
    np.testing.assert_allclose(
        benefit, 0.5 * sig * ((m[:, 0] - alt[:, 0]) - (m[:, 1] - alt[:, 1]))
    )
    obs = dict(
        recover=agree,
        x=50.0 + 50.0 * sig * s[:, 0],
        y=50.0 - 50.0 * sig * s[:, 1],
        independent=decode(s, fake),
        winner_only=decode(train("u"), sig),
        loser_only=decode(train("v"), sig),
        disagree=50.0 * np.abs(s[:, 0] - s[:, 1]),
        ties=50.0 * (s == 0).sum(1),
        taught=taught.mean(1),
        untaught=(m + alt - taught).mean(1),
        accuracy_advantage=benefit,
        loss_advantage=0.5 * sig * (l[:, 0] - l[:, 1]),
    )
    assert np.array_equal((obs["x"] + obs["y"]) / 2, obs["recover"])
    z = dict(
        recovery=summary(obs),
        without_shared=summary(dict(recover=agree[shared].reshape(len(sig), -1))),
        train=partition(rec["metrics"], True, n),
        held=partition(rec["metrics"], False, n),
    )
    if is_primary:
        z["test"] = sharp(agree - 50.0, link, draws)
        z["intervals"] = fs.summarize(
            {k: obs[k] for k in ("recover", "loss_advantage", "accuracy_advantage")},
            np.ones(n, dtype=bool),
            reps=draws,
            seed=3959,
        )
    return z


def analyze(x, ref, length, designs, draws=DRAWS):
    assert x.shape == (len(designs), 2, *ref.shape)
    assert length.shape == ref.shape and (length > 0).all()
    assert np.isfinite(x).all() and len(designs[0]["assigned"]) > 32
    views = dict(
        gain=x - ref,
        raw=x,
        per_gain=(x - ref) / length,
        per_raw=x / length,
        base=np.broadcast_to(ref, x.shape),
    )
    assert tuple(views) == VIEWS
    result = {k: one(z, designs, k == "gain", draws) for k, z in views.items()}
    assert result["base"]["recovery"]["recover"]["mean"] == 50.0
    return result
