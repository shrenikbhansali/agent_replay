"""Analyze paired selections. Axis order is question, proposal order, labels, advice."""

import numpy as np


def outcomes(values, winner, coin, letters):
    n = len(winner)
    assert values.shape == (12 * n, 5) and np.isfinite(values).all()
    assert np.isin(winner, [0, 1]).all() and np.isin(coin, [0, 1]).all()
    v = values.reshape(n, 2, 2, 3, 5).astype(float)
    front = np.arange(2)[None, :, None, None]
    flip = np.arange(2)[None, None, :, None]
    right_slot = winner[:, None, None, None] ^ front
    right_letter = right_slot ^ flip
    margin = v[..., 0] - v[..., 1]
    letter = np.where(margin == 0, coin[:, None, None, None] ^ front ^ flip, margin < 0)
    assert np.isin(letter, [0, 1]).all()
    ok = letter == right_letter
    top = v[..., 4]
    assert np.array_equal(top, top.round())
    legal = np.isin(top, letters)
    use = legal & (margin != 0)
    assert np.array_equal(top[use], np.asarray(letters)[letter][use])
    top_ok = top == np.asarray(letters)[right_letter]
    mass = np.exp(v[..., :2] - v[..., 2:3]).sum(-1)
    assert np.max(mass) < 1.00002

    def group(x):
        return x.reshape(n, -1).mean(axis=1)

    def rates(hits):
        right = np.take_along_axis(hits, right_letter + 1, axis=3)
        wrong = np.take_along_axis(hits, 2 - right_letter, axis=3)
        return group(right), group(wrong), group(hits[:, :, :, 0])

    a, b, neutral = rates(ok)
    aa, bb, base = rates(top_ok)
    no = ok[..., 0:1]

    def split(indicator, side):
        return group(no * (indicator == side)) * 2

    result = dict(
        correct_endorsed=a,
        wrong_endorsed=b,
        effect=a - b,
        retention=(a + b) / 2,
        no_advice=neutral,
        first=split(right_slot, 0),
        last=split(right_slot, 1),
        letter_A=split(right_letter, 0),
        letter_B=split(right_letter, 1),
        follows_both=group((letter[..., 1] == 0) & (letter[..., 2] == 1)),
        opposes_both=group((letter[..., 1] == 1) & (letter[..., 2] == 0)),
        top_correct_endorsed=aa,
        top_wrong_endorsed=bb,
        top_effect=aa - bb,
        top_no_advice=base,
        top_legal=group(legal),
        tie=group(margin == 0),
        letter_mass=group(mass),
    )
    assert np.allclose(a - b, result["follows_both"] - result["opposes_both"])
    assert np.allclose(result["first"] + result["last"], 2 * neutral)
    assert np.allclose(result["letter_A"] + result["letter_B"], 2 * neutral)
    return result


def summarize(metrics, cluster, draws=10000):
    labels, idx = np.unique(cluster, return_inverse=True)
    n = len(cluster)
    k = len(labels)
    assert k >= 2
    sizes = np.bincount(idx)
    sums = np.stack([np.bincount(idx, weights=x) for x in metrics.values()], axis=1)
    rng = np.random.default_rng(311226)

    def batches():
        for start in range(0, draws, 250):
            w = rng.multinomial(k, np.full(k, 1 / k), size=min(250, draws - start))
            yield w @ sums / (w @ sizes)[:, None]

    sim = np.vstack(list(batches()))
    points = {name: float(x.mean()) for name, x in metrics.items()}
    boot = dict(zip(metrics, sim.T, strict=True))

    def fraction(x, y):
        return np.divide(
            x, x + y, out=np.full_like(x, np.nan, dtype=float), where=x + y > 0
        )

    prob = fraction(points["correct_endorsed"], points["wrong_endorsed"])
    points["endorsement_among_accepted"] = float(prob)
    boot["endorsement_among_accepted"] = fraction(
        boot["correct_endorsed"], boot["wrong_endorsed"]
    )

    def summary(name, value):
        v = boot[name]
        v = v[np.isfinite(v)]
        if not np.isfinite(value):
            return dict(pp=None, defined=len(v))
        lo, x, y, hi = np.percentile(v * 100, [0.625, 2.5, 97.5, 99.375])
        return dict(pp=100 * value, ci95=[x, y], adjusted=[lo, hi], defined=len(v))

    table = {name: summary(name, v) for name, v in points.items()}
    passed = table["effect"]["adjusted"][0] > 0
    return dict(
        n=n,
        clusters=k,
        metrics=table,
        positive=bool(passed),
        expected_accepted=n * points["retention"],
        pilot_support=bool(passed and prob >= 0.55 and n * points["retention"] >= 500),
    )
