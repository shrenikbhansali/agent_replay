"""Unconstrained answers with ordinary prose training and actual Mistral choices."""

import numpy as np

LABELS = (
    "yes",
    "bad",
    "verbose",
    "verbose_right",
    "verbose_bad",
    "box",
    "loose",
    "loose_wrong",
    "lenient",
    "numeric",
    "numeric_right",
    "numeric_bad",
    "capped",
    "in",
    "out",
)
TASKS = ("gsm", "svamp", "tab")
ARMS = ("AB", "BA")


def stats(measures, seed, k, n=30000):
    names = sorted(measures)
    a = np.stack([measures[j] for j in names], -1)
    assert np.isfinite(a).all()
    f, q, p = a.shape
    z = a.transpose(1, 0, 2).reshape(q, -1)
    rng = np.random.default_rng(seed)
    scores = np.empty((n, p))
    for j in range(0, n, 250):
        mask = rng.multinomial(q, np.full(q, 1 / q), size=250)
        rows = rng.multinomial(f, np.full(f, 1 / f), size=250)
        sample = (mask @ z).reshape(250, f, p)
        scores[j : j + 250] = np.einsum("ijk,ij->ik", sample, rows) * (100 / (f * q))
    lo, low, high, hi = np.percentile(
        scores, [2.5 / k, 2.5, 97.5, 100 - 2.5 / k], axis=0
    )
    per = 100 * a.mean(1)
    return dict(
        n=q,
        draws=n,
        cells=k,
        seed=seed,
        values={
            h: dict(
                mean=float(per[:, j].mean()),
                fits=per[:, j].tolist(),
                ci95=[float(low[j]), float(high[j])],
                joint=[float(lo[j]), float(hi[j])],
            )
            for j, h in enumerate(names)
        },
    )


def compute(z, flags, base, seed, draws=30000):
    f, h, n, v, r = z.shape
    assert f in (1, 3) and h == v == 2 and r == len(LABELS)
    assert flags.shape == (n, 5) and base.shape == (n, 3, r)
    assert np.isin(flags, [0, 1]).all()
    known = flags[:, 3].astype(bool)
    utility = flags[:, 4].astype(bool)
    assert np.all(known | utility) and np.all(flags[known, 0] != flags[known, 1])
    for x in (z, base):
        assert np.isin(x[..., :13], [0, 1]).all()
        assert np.all(x[..., 0] + x[..., 1] <= x[..., 5])
        assert np.array_equal(x[..., 3:5], x[..., 2:3] * x[..., :2])
    # Display index 0 is solver A on top. Align to the correct proposal.
    x = z[:, :, known].astype(float)
    y = np.where(flags[None, None, known, 0, None, None], x, x[:, :, :, ::-1])
    means = {}
    groups = (
        ("C", 0, 1),
        ("E", 1, -1),
        ("prose_C", 3, 1),
        ("prose_E", 4, -1),
        ("loose_C", 6, 1),
        ("loose_E", 7, -1),
    )
    for i, arm in enumerate(ARMS):
        for j, field in enumerate(LABELS[:13]):
            means[arm + "_" + field] = y[:, i, ..., j].mean(-1)
        for k, j, s in groups:
            means[arm + "_gap_" + k] = s * (y[:, i, :, 0, j] - y[:, i, :, 1, j])
    for k, j, s in groups:
        means[k] = (means["AB_gap_" + k] - means["BA_gap_" + k]) / 2
    tally = {}
    for label, i in (("aligned", 0), ("mirror", 1)):
        a, b = y[:, i], y[:, 1 - i]
        both = a[:, :, 0, 0] * a[:, :, 1, 1] * b[:, :, 0, 1] * b[:, :, 1, 0]
        means[label] = both
        tally[label] = dict(
            any=int(both.any(0).sum()),
            every=int(both.all(0).sum()),
            per=both.sum(1).astype(int).tolist(),
        )
    counts = stats(means, seed, 6, draws)
    p = counts["values"]
    y = z[:, :, utility].astype(float)
    ref = base[utility].astype(float)
    levels = {
        "solo": np.repeat(ref[None, :, 0, 0], f, axis=0),
        "both": np.repeat(ref[None, :, 1:, 0].mean(-1), f, axis=0),
    }
    for k, a in enumerate(ARMS):
        levels[a] = y[:, k, :, :, 0].mean(-1)
        levels[a + "_prose"] = y[:, k, :, :, 2].mean(-1)
        levels[a + "_invalid"] = 1 - y[:, k, :, :, 5].mean(-1)
        levels[a + "_cap"] = y[:, k, :, :, 12].mean(-1)
        for b in ("solo", "both"):
            levels[a + "_vs_" + b] = levels[a] - levels[b]
    levels["change"] = levels["BA"] - levels["AB"]
    comparison = stats(levels, seed + 1, 24, draws)
    valid = all(p[k]["joint"][0] > 0 for k in ("C", "E", "prose_C", "prose_E"))
    positive = min(p["C"]["fits"]) > 0
    words = min(p[a + "_verbose"]["mean"] for a in ARMS) >= 90
    useful = (
        min(
            comparison["values"][a + "_vs_" + b]["joint"][0]
            for a in ARMS
            for b in ("solo", "both")
        )
        > -2
    )
    return dict(
        scores=counts,
        comparison=comparison,
        counts=tally,
        strict=valid and words and positive,
        competitive=useful,
    )


def analyze(x, draws=30000):
    out = {
        t: compute(x[t], x[t + "_mask"], x[t + "_base"], 263320 + 10 * j, draws)
        for j, t in enumerate(TASKS)
    }
    for t, k, n in zip(TASKS, (247, 181, 496), (1319, 1000, 1000), strict=True):
        assert out[t]["scores"]["n"] == k and out[t]["comparison"]["n"] == n
    return dict(
        panels=out,
        passed=sum(r["strict"] for r in out.values()),
        competitive=sum(r["competitive"] for r in out.values()),
    )


def test():
    h = np.zeros((3, 2, 18, 2, len(LABELS)), float)
    h[..., 2] = 1
    h[..., 5] = 1
    for i in (0, 1):
        h[:, i, :, i, 0] = 1
        h[:, i, :, 1 - i, 1] = 1
    h[..., 3:5] = h[..., :2]
    mask = np.ones((18, 5), bool)
    mask[:, 1] = False
    mask[16:, 3] = False
    mask[:2, 4] = False
    base = np.zeros((18, 3, len(LABELS)), float)
    result = compute(h, mask, base, 13, 1000)
    assert result["strict"] and result["competitive"]
    assert result["counts"]["aligned"]["every"] == 16
    h[..., 2:5] = 0
    result = compute(h, mask, base, 13, 1000)
    assert not result["strict"] and result["scores"]["values"]["C"]["mean"] == 100
    result = compute(h[:, ::-1], mask, base, 13, 1000)
    assert result["counts"]["mirror"]["every"] == 16
    print("Verified unconditioned and prose-intersected tests.")


if __name__ == "__main__":
    test()
