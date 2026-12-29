"""Half gap contrasts in the two-by-two upstream letter experiment."""

import numpy as np

ARMS = ("AB", "Match", "Other", "BA")


def estimates(cells, signs):
    assert cells.shape[-1] == 16
    q = cells.reshape((*cells.shape[:-1], 4, 4))
    assert set(signs) <= set((-1, 0, 1))
    out = {}
    for name, t in (("correct", q[..., :2]), ("error", q[..., 3:1:-1])):
        g = t[..., 0] - t[..., 1]
        for j, arm in enumerate(ARMS):
            out[name + "_" + arm] = g[..., j]
            out[name + "_" + arm + "_low"] = t[..., j, :].min(-1)
            out[name + "_" + arm + "_mean"] = t[..., j, :].mean(-1)
        ab, x, y, ba = (g[..., j] for j in range(4))
        total = (ab - ba) / 2
        match1 = (ab - x) / 2
        match2 = (y - ba) / 2
        match = (match1 + match2) / 2
        other = (ab - y + x - ba) / 4
        if not np.allclose(total, match + other):
            raise AssertionError("factorial decomposition")
        v = dict(
            raw=total,
            first=match1,
            second=match2,
            matched=match,
            remainder=other,
            interaction=match1 - match2,
            totaligned=signs[0] * total,
            maligned=signs[1] * match,
        )
        for k, val in v.items():
            out[name + "_" + k] = val
    return out


def levels(cells):
    v = cells.reshape((*cells.shape[:-1], 4, 2))
    out = {}
    for j, k in enumerate(ARMS):
        out[k + "_average"] = v[..., j, :].mean(-1)
        out[k + "_lower"] = v[..., j, :].min(-1)
        out[k + "_first"] = v[..., j, 0]
        out[k + "_second"] = v[..., j, 1]
    for what in ("average", "lower"):
        out[what + "_change"] = out["BA_" + what] - out["AB_" + what]
    return out


def bands(z, fn, rng, reps):
    f, n, d = z.shape
    assert f in (1, 3) and n > 0 and np.isin(z, [0, 1]).all()
    y = fn(z.mean((0, 1)))
    fits = fn(z.mean(1))
    a = np.full(f, 1 / f)
    b = np.full(n, 1 / n)
    mat = z.transpose(1, 0, 2).reshape(n, -1).astype(float)
    ds = {k: [] for k in y}
    for i in range(0, reps, 200):
        size = min(reps - i, 200)
        u = rng.multinomial(f, a, size=size)
        w = rng.multinomial(n, b, size=size)
        s = (w @ mat).reshape(size, f, d)
        boot = fn(np.einsum("aj,ajd->ad", u, s) / (f * n))
        for k, v in boot.items():
            ds[k].append(v)
    result = {}
    for k, t in y.items():
        lower, x, r, h = np.percentile(
            100 * np.concatenate(ds[k]), [2.5 / 24, 2.5, 97.5, 100 - 2.5 / 24]
        )
        result[k] = dict(
            mean=float(100 * t),
            fits=(100 * fits[k]).tolist(),
            ci95=[float(x), float(r)],
            adjusted=[float(lower), float(h)],
        )
    return result


def compute(data, signs, seed=189841, draws=10000):
    def pack(fields):
        return np.stack([data[a][k] for a in ARMS for k in fields], axis=-1).astype(
            float
        )

    raw = pack(["value_0", "value_1", "wrong_0", "wrong_1"])
    whole = pack(["full0", "full1"])
    r = raw.reshape((*raw.shape[:-1], 4, 4))
    assert (r[..., :2] + r[..., 2:] <= 1).all()
    assert raw.shape[0] == whole.shape[0]
    rng = np.random.default_rng(seed)
    a = bands(raw, lambda z: estimates(z, signs), rng, draws)
    b = bands(whole, levels, rng, draws)
    results = {}
    for k, metric in (("total", "totaligned"), ("matched", "maligned")):
        u = a["correct_" + metric]
        v = a["error_" + metric]
        results[k] = dict(
            advance=bool(
                min(u["mean"], v["mean"]) > 0 and max(u["mean"], v["mean"]) > 3
            ),
            supported=bool(
                min(u["fits"]) > 0 and min(u["adjusted"][0], v["adjusted"][0]) > 0
            ),
        )
    return dict(
        n=raw.shape[1],
        full_n=whole.shape[1],
        fits=len(raw),
        seed=seed,
        draws=draws,
        decision=results,
        contrast=a,
        levels=b,
    )


def test():
    z = np.ones((3, 32))

    def condition(sign):
        q = int(sign > 0)
        return dict(
            value_0=z * q,
            value_1=z * (1 - q),
            wrong_0=z * (1 - q),
            wrong_1=z * q,
            full0=z * q,
            full1=z * (1 - q),
        )

    for v in (1, -1):
        x = condition(v)
        y = condition(-v)
        for i, r in enumerate(([x, y, x, y], [x, x, y, y], [x, x, x, x], [x, y, y, x])):
            data = dict(zip(ARMS, r, strict=True))
            a = compute(data, (v, v), draws=200)
            for n in ("total", "matched"):
                success = i in (0, 1) if n == "total" else i == 0
                assert a["decision"][n] == dict(advance=success, supported=success)
            b = compute(data, (-v, -v), draws=200)
            assert not b["decision"]["total"]["advance"]
            c = compute(data, (0, 0), draws=200)
            assert not c["decision"]["matched"]["advance"]
            if i == 3:
                assert abs(a["contrast"]["correct_interaction"]["mean"]) == 200
            if i == 0:
                assert a["contrast"]["error_maligned"]["mean"] == 100
    print(
        "Verified both signs, null, pure interaction, matched and unmatched assignments."
    )


if __name__ == "__main__":
    test()
