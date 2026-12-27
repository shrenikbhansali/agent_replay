"""Replacement utility under binary preferences, including the contribution of the rival."""

from itertools import combinations
import numpy as np

from . import upgrade_map as design

METHODS = ("zero", "common", "direct", "product")
G = "G"
J = "J"


def choice(score):
    """From arm x prompt x generator to P(t over k)."""
    assert np.isfinite(score).all()
    return 0.5 + 0.5 * np.sign(score[..., :, None] - score[..., None, :])


def check_probability(p, q):
    assert p.shape == (14, *q.shape, q.shape[-1]) and q.ndim == 2
    assert p.min() >= 0 and p.max() <= 1 and np.isfinite(q).all()
    np.testing.assert_allclose(p + p.swapaxes(-1, -2), 1, atol=1e-12, rtol=0)


def common(p):
    assert p.shape[0] == 14 and p.shape[-1] == p.shape[-2] == 8
    signs = design.signs()
    gap = []
    for i, j in combinations(range(8), 2):
        up = (signs[:, i] - signs[:, j]) * 0.5
        assert (up == 1).sum() == (up == -1).sum() == 4
        gap.append(p[up == 1, :, i, j].mean() - p[up == -1, :, i, j].mean())
    return float(np.mean(gap))


def menus(i, j, k, q):
    """Expand the old, new and rival utility for each scheduled triple."""
    return q[:, i], q[:, j], q[:, k]


def contract(W, prob):
    # Each prompt and generator triple uses its own subset of policies.
    return np.einsum("cd,cnd->nd", W, prob, optimize=False)


def outcomes(p, q, plan, kind):
    """All quantities are in the original units of the reported judge score."""
    check_probability(p, q)
    i, j, k = design.roles(plan)
    assert max(i.max(), j.max(), k.max()) < q.shape[1]
    old, new, other = menus(i, j, k, q)
    high, low = design.conditions(plan, kind)
    diff = high - low
    pre = p[:, :, i, k]
    post = p[:, :, j, k]
    a = old - other
    b = new - other
    r0 = contract(diff, pre)
    r1 = contract(diff, post)
    pre_gain = pre * a[None, ...]
    post_gain = post * b[None, ...]
    initial_h = other + contract(high, pre_gain)
    final_h = other + contract(high, post_gain)
    initial_l = other + contract(low, pre_gain)
    final_l = other + contract(low, post_gain)
    plus = final_h - initial_h
    minus = final_l - initial_l
    effect = plus - minus
    np.testing.assert_allclose(effect, r1 * b - r0 * a, rtol=0, atol=1.0e-11)
    np.testing.assert_allclose(effect, contract(diff, post_gain - pre_gain), atol=1.0e-11, rtol=0)
    strength = b - a if kind == G else (a + b) / 2
    return dict(
        initial_plus=initial_h,
        final_plus=final_h,
        initial_minus=initial_l,
        final_minus=final_l,
        plus=plus,
        minus=minus,
        effect=effect,
        old=old,
        new=new,
        rival=other,
        solo=new - old,
        feature=strength,
        r_old=r0,
        r_new=r1,
        old_choice_plus=contract(high, pre),
        old_choice_minus=contract(low, pre),
        new_choice_plus=contract(high, post),
        new_choice_minus=contract(low, post),
    )


def decompose(values, rho):
    q0 = values["old"] - values["rival"]
    q1 = values["new"] - values["rival"]
    p0, p1 = values["r_old"], values["r_new"]
    base = rho * values["feature"].mean(0)
    direct = values["effect"].mean(0)
    product = p1.mean(0) * q1.mean(0) - p0.mean(0) * q0.mean(0)

    def cov(p, q):
        return ((p - p.mean(0)) * (q - q.mean(0))).mean(0)

    covariance = cov(p1, q1) - cov(p0, q0)
    response = product - base
    np.testing.assert_allclose(base + response + covariance, direct, atol=1e-11, rtol=0)
    return dict(
        common=base,
        product=product,
        direct=direct,
        zero=0 * base,
        mean_residual=response,
        covariance=covariance,
    )


def fit(cal, scores, plans):
    p = choice(scores)
    rho = common(p)
    forecasts = {}
    for task, plan in plans.items():
        forecasts[task] = {}
        for kind in design.LABELS:
            v = outcomes(p, cal, plan, kind)
            bits = decompose(v, rho)
            expected = np.array([z["gain" if kind == G else "midpoint"] for z in plan["members"]])
            np.testing.assert_allclose(expected, v["feature"].mean(0), atol=1e-12, rtol=0)
            forecasts[task][kind] = {k: bits[k].tolist() for k in METHODS}
    return dict(rho=rho, forecasts=forecasts)


def features(plan):
    i, j, k = design.roles(plan)
    arr = np.stack([i, j, k])
    mid = np.array([z["midpoint"] for z in plan["members"]])
    band = np.array([z["band"] for z in plan["members"]])
    llama = np.isin(arr[:2], [2, 3, 4]).all(0)
    return dict(
        all=np.ones(len(i), bool),
        rival_below=mid > 0,
        rival_above=mid < 0,
        weak=band == "low",
        strong=band == "high",
        llama=llama,
        no_api=(arr >= 2).all(0),
        no_vicuna=(arr != 5).all(0),
    )


def controls(plan, q, z, words):
    assert q.shape == words.shape == z.shape and np.isfinite(z).all()
    i, j, k = design.roles(plan)
    cal = np.asarray(plan["calibrated"])
    assert q.shape[1] == len(cal)
    best = plan["best"]

    def rules(t):
        l, r = q[:, t], q[:, k]

        def pick(s):
            return np.where(s[:, t] > s[:, k], l, np.where(s[:, t] < s[:, k], r, (l + r) / 2))

        return dict(
            candidate=l,
            rival=r,
            uniform=(l + r) / 2,
            ref=pick(z),
            short=pick(-words.astype(float)),
            long=pick(words.astype(float)),
            oracle=np.maximum(l, r),
            best_pair=pick(cal[None, :]),
            best_roster=np.broadcast_to(q[:, best, None], l.shape),
        )

    before, after = rules(i), rules(j)
    return {
        key: dict(initial=before[key], final=after[key], gain=after[key] - before[key])
        for key in before
    }


def masks(plan, clips, mention, words):
    assert clips.shape == mention.shape == words.shape
    i, j, k = design.roles(plan)
    counts = np.stack([words[:, x] for x in (i, j, k)])
    exclusions = clips | mention
    return dict(
        close_length=(counts.max(0) <= 2 * counts.min(0)) & (counts.min(0) > 0),
        clean=~(exclusions[:, i] | exclusions[:, j] | exclusions[:, k]),
    )


def summarize_selected(values, mask):
    assert values["effect"].shape == mask.shape
    n = mask.sum(0)
    ok = n > 0
    estimate = (
        {k: float((((val * mask).sum(0)[ok]) / n[ok]).mean()) for k, val in values.items()}
        if ok.any()
        else {}
    )
    return dict(
        cells=int(mask.size),
        count=int(n.sum()),
        triples=int(ok.sum()),
        omitted=int((~ok).sum()),
        values=estimate,
    )


def winner_fraction(a, b):
    def direction(x):
        return np.where(np.abs(x) < 1e-10, 0.0, np.sign(x))

    return np.mean(0.5 + 0.5 * direction(a) * direction(b), axis=-1)


def monte_carlo_weights(n, draws=10000):
    rng = np.random.default_rng(146711)
    return rng.multinomial(n, np.full(n, 1 / n), size=draws) / float(n)


def interval(point, samples):
    assert np.isfinite(point) and np.isfinite(samples).all()
    bounds = np.percentile(samples, [1.25, 2.5, 97.5, 98.75])
    return dict(point=float(point), ci95=bounds[[1, 2]].tolist(), ci975=bounds[[0, 3]].tolist())


def summarize(out, plan, expected, scale, rho, w):
    """Inference draws prompts; sources, calibration, training and contrast weights stay fixed."""
    i, j, k = design.roles(plan)
    selection = features(plan)
    effects = out["effect"]
    assert w.shape[1] == len(effects)
    per_triple = effects.mean(0)
    draws = w @ effects
    avg = per_triple.mean()
    means = {k: v.mean(0) for k, v in out.items()}
    errors = {}
    for method in METHODS:
        pred = np.array(expected[method])
        assert pred.shape == (len(i),)
        true = scale * per_triple
        samples = scale * draws
        errors[method] = dict(
            mean=float(pred.mean()),
            mae=interval(abs(pred - true).mean(), abs(samples - pred).mean(1)),
            sign=interval(winner_fraction(pred, true), winner_fraction(pred, samples)),
        )

    # Best comparator is recalculated on every bootstrap draw.
    def mae(y, which):
        return np.abs(scale * y - np.array(expected[which])).mean(-1)

    def margin(y):
        alt = np.stack([mae(y, h) for h in METHODS if h != "common"])
        return alt.min(0) - mae(y, "common")

    shares = decompose(out, rho)
    summary = {}
    for key, use in selection.items():
        if not use.any():
            summary[key] = dict(n=0)
            continue
        summary[key] = dict(
            n=int(use.sum()),
            means={k: float(v[use].mean()) for k, v in means.items()},
            delta=interval(per_triple[use].mean(), draws[:, use].mean(-1)),
            explain={k: float(v[use].mean()) for k, v in shares.items()},
        )
    below = selection["rival_below"]
    above = selection["rival_above"]
    split = None
    if below.any() and above.any():
        split = interval(
            per_triple[below].mean() - per_triple[above].mean(),
            draws[:, below].mean(-1) - draws[:, above].mean(-1),
        )
    pairs = []
    for a, b in sorted(set(zip(i.tolist(), j.tolist()))):
        sel = (i == a) & (j == b)
        pairs.append(
            dict(
                old=a,
                new=b,
                n=int(sel.sum()),
                means={k: float(v[sel].mean()) for k, v in means.items()},
                contrast=interval(per_triple[sel].mean(), draws[:, sel].mean(-1)),
            )
        )
    assert len(pairs) == plan["count"]
    return dict(
        triples=len(i),
        responses=w.shape[1],
        primary=interval(avg, draws.mean(-1)),
        strata=summary,
        threshold=split,
        by_pair=pairs,
        positive=sum(z["contrast"]["point"] > 1e-10 for z in pairs),
        solo_reversals=sum(z["means"]["solo"] < -1e-10 for z in pairs),
        predictors=errors,
        common_advantage=interval(margin(per_triple), margin(draws)),
        per_triple={k: v.tolist() for k, v in means.items()},
    )
