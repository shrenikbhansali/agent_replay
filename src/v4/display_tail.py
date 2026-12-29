"""Grid approximation to the full paired three-fit and item bootstrap distribution."""

from itertools import product, combinations_with_replacement
import numpy as np
from scipy.fft import next_fast_len, rfft, irfft


def convolution(x):
    x = np.asarray(x)
    n = len(x)
    base = int(x.min())
    endpoint = int(x.max())
    stop = n * (endpoint - base) + 1
    length = next_fast_len(stop, real=True)
    histogram = np.bincount(x - base) / n
    transform = rfft(histogram, n=length, workers=1)
    transform **= n
    raw = irfft(transform, n=length, workers=1)
    err = max(
        abs(float(raw[:stop].sum()) - 1),
        float(np.abs(raw[stop:]).sum()),
        float(-raw[raw < 0].sum()),
    )
    assert err < 1e-8, err
    law = raw[:stop].clip(0)
    law /= law.sum()
    scores = np.arange(stop, dtype=float) / n + base
    center = float(scores @ law)
    scores -= center
    scores **= 2
    variance = float(scores @ law)
    assert abs(center - x.mean()) < 1.0e-5 and abs(variance - x.var() / n) < 1.0e-3, (
        center,
        variance,
    )
    return n * base, law, err


def distribution(values, h):
    # Input and grid are percentage points. Each fit choice applies to ALL problems.
    f, n = values.shape
    assert f == 3 and n > 0 and 0 < h <= 1
    m = round(float(values.min()) / h) - 1
    k = round(float(values.max()) / h) + 1
    lower = n * m
    result = np.zeros(n * (k - m) + 1)
    cells = 0
    err = 0.0
    for fits in combinations_with_replacement(range(f), f):
        x = values[list(fits)].mean(axis=0)
        y = np.rint(x / h).astype(np.int64)
        assert np.max(np.abs(y * h - x)) <= h / 2 + 1e-10
        weight = {1: 1, 2: 3, 3: 6}[len(set(fits))]
        start, p, z = convolution(y)
        i = start - lower
        assert i >= 0 and i + len(p) <= len(result)
        result[i : i + len(p)] += p * (weight / 27)
        cells += weight
        err = max(err, z)
    assert cells == 27 and abs(result.sum() - 1) < 1e-10
    return lower, result, err


def percentiles(values, h):
    start, x, err = distribution(values, h)
    cdf = x.cumsum()
    out = {}
    n = values.shape[1]
    for name, p in (("low", 0.025 / 6), ("high", 1 - 0.025 / 6), ("median", 0.5)):
        i = int(cdf.searchsorted(p))
        point = (start + i) * h / n
        out[name] = dict(value=point, range=[point - h / 2, point + h / 2])
    # P(X <= 0) lies between P(Y <= -h/2) and P(Y <= h/2)
    out["zero_cdf"] = [
        float(x[: max(0, min(len(x), int(np.floor(q * n)) - start + 1))].sum())
        for q in (-0.5, 0.5)
    ]
    out["mass_error"] = err
    out["grid"] = h
    return out


def brute():
    vals = np.array([[0.12, 0.73, -0.7], [-1.01, -0.13, 0.21], [0.66, -0.81, 0.5]])
    for h in (0.02, 0.04):
        k, law, err = distribution(vals, h)
        brute = np.zeros_like(law)
        for fits in product(range(3), repeat=3):
            v = np.rint(vals[list(fits)].mean(0) / h).astype(int)
            for idx in product(range(3), repeat=3):
                brute[int(v[list(idx)].sum()) - k] += 1
        assert np.abs(law - brute / 729).sum() < 1e-10
    for v in (-1.0, 0.0, 1.0):
        p = percentiles(np.full((3, 4), v), 0.02)
        assert p["low"]["value"] == p["high"]["value"] == v
    print("Brute-force grid and constant cases agree", flush=True)


if __name__ == "__main__":
    brute()
