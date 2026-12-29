"""Paired changes to a public list. Axes are fit, history, size, position and item."""

import numpy as np

DRAWS = 10_000
FIELDS = ("pass", "strict", "any_copy", "winner_copy", "missing", "capped")


def report(grades, eligible, seed):
    x = np.array(grades["pass"])
    assert x.ndim == 5 and x.shape[1:4] == (2, 2, 2)
    n, j = x.shape[0], x.shape[-1]
    assert n in (1, 3) and j > 0 and set(grades) == set(FIELDS)
    for a in grades.values():
        assert a.shape == x.shape and np.isin(a, [0, 1]).all()
    assert np.all(grades["winner_copy"] <= grades["any_copy"])
    assert eligible.shape == (j,) and eligible.dtype.kind == "b"

    def evaluate(values, mask):
        z = values.astype(np.int64)[..., mask]
        p = z.shape[-1]
        assert p > 0
        rng = np.random.default_rng(seed)
        questions = rng.integers(p, size=(DRAWS, p))
        fits = rng.integers(n, size=(DRAWS, n))
        # Draw complete questions and complete fits. Use integer counts before scaling.
        qw = np.zeros((DRAWS, p), np.int32)
        np.add.at(qw, (np.arange(DRAWS)[:, None], questions), 1)
        sums = qw @ z.reshape(-1, p).T
        totals = sums.reshape(DRAWS, n, 2, 2, 2)[np.arange(DRAWS)[:, None], fits].sum(
            axis=1
        )
        rates = np.concatenate([z.sum(-1) * n, totals], axis=0) * 100 / (n * p)

        def band(a):
            v = a[n:]
            return dict(
                mean=float(np.mean(a[:n])),
                each=a[:n].tolist(),
                ci95=np.percentile(v, [2.5, 97.5]).tolist(),
                joint=np.percentile(v, [0.625, 99.375]).tolist(),
            )

        first, last = rates[..., 0], rates[..., 1]
        gap = first - last
        diff = gap[:, 0] - gap[:, 1]
        out = {"n": p}
        for k, label in enumerate(("full", "pair")):
            group = {}
            for a, h in enumerate(("Logged", "Reflect")):
                f, last_side = first[:, a, k], last[:, a, k]
                group[h] = dict(
                    first=band(f),
                    last=band(last_side),
                    gap=band(f - last_side),
                    average=band((f + last_side) / 2),
                )
            f = first[:, 1, k] - first[:, 0, k]
            last_side = last[:, 1, k] - last[:, 0, k]
            group.update(
                effect=band(diff[:, k]),
                gain_first=band(f),
                gain_last=band(last_side),
                gain=band((f + last_side) / 2),
            )
            out[label] = group
        out["interaction"] = band(diff[:, 0] - diff[:, 1])
        return out

    all_rows = evaluate(x, np.ones(j, bool))
    strict = evaluate(grades["strict"], eligible) if eligible.any() else None

    def support(b):
        return n == 3 and min(b["each"]) > 0 and b["joint"][0] > 0

    return dict(
        fits=n,
        seed=seed,
        draws=DRAWS,
        primary=all_rows,
        rational=strict,
        full_supported=support(all_rows["full"]["effect"]),
        difference_supported=support(all_rows["interaction"]),
        diagnostics={
            k: (v.mean(axis=(0, 4)) * 100).tolist()
            for k, v in grades.items()
            if k not in ("pass", "strict")
        },
    )


def test():
    import itertools

    rng = np.random.default_rng(767)
    shape = (3, 2, 2, 2, 39)
    d = {k: np.zeros(shape, "u1") for k in FIELDS}
    y = d["pass"]
    y[:, 0, 0, 0] = 1
    y[:, 1, 0, 1] = 1
    y[:, :, 1, :, :] = 1
    mask = np.ones(39, bool)
    a = report(d, mask, 771)
    assert a["full_supported"] and a["difference_supported"]
    assert a["primary"]["full"]["effect"]["mean"] == 200
    assert a["primary"]["interaction"]["joint"] == [200.0, 200.0]
    assert a["primary"]["pair"]["effect"]["mean"] == 0
    y[:] = rng.integers(2, size=shape)
    a = report(d, mask, 121)
    z = 100 * sum(
        (-1) ** sum(coord) * y[(slice(None), *coord)].astype(float).mean()
        for coord in itertools.product(range(2), repeat=3)
    )
    assert np.isclose(z, a["primary"]["interaction"]["mean"])
    flip = report({k: v[:, ::-1] for k, v in d.items()}, mask, 121)
    assert np.allclose(
        a["primary"]["interaction"]["joint"],
        -np.asarray(flip["primary"]["interaction"]["joint"])[::-1],
    )
    for k in ("full", "pair"):
        r = a["primary"][k]
        assert np.allclose(
            r["effect"]["each"],
            np.subtract(r["gain_last"]["each"], r["gain_first"]["each"]),
        )
    print(
        "checked within-problem interactions, fit pairing, reversal and accuracy changes"
    )


if __name__ == "__main__":
    test()
