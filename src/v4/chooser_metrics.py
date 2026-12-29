"""Student effects for a chooser with a direction determined before student testing."""

import numpy as np

NAMES = ("Shared", "Crossed", "Independent")


def readout(a, b, sign):
    # a, b contain estimates in the same order as NAMES. Last axis is the
    # two displays, valid first then valid last. b counts the specific error.
    assert a.shape == b.shape and a.shape[-2:] == (3, 2) and sign in (-1, 0, 1)
    v = {}
    for z, name in enumerate(NAMES):
        v[name + "_mean"] = a[..., z, :].mean(-1)
        for j in (0, 1):
            v[name + "_correct" + str(j + 1)] = a[..., z, j]
            v[name + "_error" + str(j + 1)] = b[..., z, j]
    for arr, field in ((a, "accuracy"), (b[..., ::-1], "error")):
        g = arr[..., 0] - arr[..., 1]
        for j, name in enumerate(NAMES):
            v[name + "_" + field] = g[..., j]
        s, x, i = (g[..., j] for j in range(3))
        # No absolute values in the directional predictions.
        v["raw_" + field] = (s - x) / 2
        v["signed_" + field] = sign * (s - x) / 2
        v["shared_less_independent_" + field] = s - i
        v["independent_effect_" + field] = sign * (s - i)
        v["midpoint_" + field] = i - (s + x) / 2
        v["reduce_abs_" + field] = abs(s) - abs(i)
    return v


def overall(a):
    assert a.shape[-2:] == (3, 2)
    v = {}
    for j, name in enumerate(NAMES):
        v[name + "_original"] = a[..., j, 0]
        v[name + "_reversed"] = a[..., j, 1]
        v[name + "_avg"] = a[..., j, :].mean(-1)
        v[name + "_worst"] = a[..., j, :].min(-1)
    for k in ("avg", "worst"):
        v["independent_gain_" + k] = v["Independent_" + k] - v["Shared_" + k]
    return v


def intervals(x, seed, compute, iters=10000):
    # x[fit,item,metric]. Resample paired fits and items, never separate calls.
    f, n, k = x.shape
    assert n > 0 and f > 0 and np.isfinite(x).all()
    v = compute(x.mean((0, 1)))
    shots = compute(x.mean(1))
    buf = {key: [] for key in v}
    rng = np.random.default_rng(seed)
    a = np.full(f, 1 / f)
    b = np.full(n, 1 / n)
    table = x.transpose(1, 0, 2).astype(float).reshape(n, -1)
    for start in range(0, iters, 125):
        u = min(iters - start, 125)
        r = rng.multinomial(f, a, size=u).astype(float)
        c = rng.multinomial(n, b, size=u).astype(float)
        data = (c @ table).reshape(u, f, k)
        rep = compute(np.einsum("ufk,uf->uk", data, r) / (f * n))
        for name, values in rep.items():
            buf[name].append(values)
    results = {}
    for key, val in v.items():
        # 95% and 1-.05/12 per-endpoint paired fit-by-item intervals.
        a, lo, hi, b = np.percentile(
            100 * np.concatenate(buf[key]), [2.5 / 12, 2.5, 97.5, 100 - 2.5 / 12]
        )
        results[key] = dict(
            mean=float(val * 100),
            fits=(100 * shots[key]).tolist(),
            ci95=[float(lo), float(hi)],
            joint=[float(a), float(b)],
        )
    return dict(n=n, fits=f, seed=seed, replicates=iters, values=results)


def summarize(data, sign, seed, iters=10000):
    def cells(keys):
        return np.stack([data[k][key] for k in NAMES for key in keys], -1).astype(float)

    x = cells(("value_0", "value_1", "wrong_0", "wrong_1"))
    y = cells(("full0", "full1"))

    def paired(v):
        a = v.reshape((*v.shape[:-1], 3, 4))
        return readout(a[..., :2], a[..., 2:], sign)

    def full(v):
        return overall(v.reshape((*v.shape[:-1], 3, 2)))

    assert np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all()
    d = x.reshape((*x.shape[:-1], 3, 4))
    assert (d[..., :2] + d[..., 2:] <= 1).all()
    result = intervals(x, seed, paired, iters)
    scale = intervals(y, seed + 1, full, iters)
    v = result["values"]

    def right(prefix):
        return (
            all(v[prefix + t]["joint"][0] > 0 for t in ("accuracy", "error"))
            and min(v[prefix + "accuracy"]["fits"]) > 0
        )

    active = right("signed_")
    independent = right("independent_effect_")
    useful = (
        v["reduce_abs_accuracy"]["ci95"][0] > 0
        and scale["values"]["independent_gain_avg"]["ci95"][0] > -1
    )
    sizes = [v["signed_" + name]["mean"] for name in ("accuracy", "error")]
    step = min(sizes) > 0 and max(sizes) > 3
    z = d[:, :, 0, :]
    w = d[:, :, 1, :]
    positive = z[:, :, 0] * z[:, :, 3] * w[:, :, 1] * w[:, :, 2]
    negative = z[:, :, 1] * z[:, :, 2] * w[:, :, 0] * w[:, :, 3]
    assert not (positive * negative).any()
    left = sign * ((z[:, :, 0] - z[:, :, 1]) - (w[:, :, 0] - w[:, :, 1])) / 2
    assert np.allclose(100 * left.mean(1), v["signed_accuracy"]["fits"])
    tally = dict(
        first=int(positive.sum()),
        last=int(negative.sum()),
        opportunities=int(positive.size),
    )
    return dict(
        effects=result,
        levels=scale,
        joint=tally,
        decision=dict(
            signal=active,
            independent=independent,
            accuracy_and_order=useful,
            advance=bool(step),
        ),
    )


def example():
    def arm(x, y):
        return {
            k: np.full((3, 8), v)
            for k, v in zip(
                ("value_0", "value_1", "wrong_0", "wrong_1", "full0", "full1"),
                (x, y, 1 - x, 1 - y, x, y),
            )
        }

    for sign in (-1, 1):
        s = arm(int(sign > 0), int(sign < 0))
        c = arm(int(sign < 0), int(sign > 0))
        data = dict(Shared=s, Crossed=c, Independent=arm(1, 1))
        x = summarize(data, sign, 516, 200)
        assert all(x["decision"].values())
        assert x["joint"]["first" if sign > 0 else "last"] == 24
        assert x["effects"]["values"]["signed_error"]["mean"] == 100
        assert x["levels"]["values"]["independent_gain_avg"]["mean"] == 50
        y = summarize({k: s for k in NAMES}, sign, 518, 200)
        assert not any(y["decision"].values())
        assert not summarize(data, -sign, 519, 200)["decision"]["advance"]
    print("Verified both signs, common preference, gain and joint decision.")


if __name__ == "__main__":
    example()
