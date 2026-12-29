"""Paired estimates across two generations. NumPy only, no training inputs."""

import numpy as np

GROUPS = ("middle", "last")
ARMS = ("AB", "BA", "Draw")
MODES = ("work", "direct")
FIELDS = (
    "correct",
    "error",
    "valid",
    "last",
    "last_error",
    "numeric",
    "capped",
    "exact_path",
    "wrong_path",
)
EVENTS = ("aligned", "mirror", "full", "reverse")


def patterns(z):
    # fit x 2 histories x problem x 2 orders x field
    def pair(h, low, p, q):
        return (
            z[:, h, :, 0, p]
            * z[:, low, :, 1, p]
            * z[:, low, :, 0, q]
            * z[:, h, :, 1, q]
        )

    return dict(
        aligned=pair(0, 1, 0, 1),
        mirror=pair(1, 0, 0, 1),
        full=pair(0, 1, 7, 8),
        reverse=pair(1, 0, 7, 8),
    )


def vectors(x):
    # fit x 5 learners x item x instruction x display x 9 scores
    assert x.ndim == 6 and x.shape[1] == 5 and x.shape[3:] == (2, 2, 9)
    assert x.shape[0] in (1, 3) and np.isin(x, [0, 1]).all()
    x = x.astype(float)
    assert (x[..., 0] + x[..., 1] <= x[..., 2]).all()
    assert (x[..., 7:9] <= x[..., :2]).all()
    assert (x[..., 1, :, 7:9] == x[..., 1, :, :2]).all()
    metrics = {}
    counts = {}
    competent = x[:, :2, :, 1, :, 0].all((1, 3))
    metrics["direct_pass"] = competent.astype(float)
    for j, group in enumerate(GROUPS):
        for i, mode in enumerate(MODES):
            z = x[:, 2 * j : 2 + 3 * j, :, i]
            p = group + "_" + mode + "_"
            for k, a in enumerate(ARMS[: z.shape[1]]):
                t = z[:, k]
                for c, name in enumerate(FIELDS):
                    metrics[p + a + "_" + name] = t[..., c].mean(-1)
                for c, name in enumerate(FIELDS[:2]):
                    metrics[p + a + "_" + name + "_gap"] = t[..., 0, c] - t[..., 1, c]
            for label, k, sign in (
                ("C", 0, 1),
                ("E", 1, -1),
                ("loose_C", 3, 1),
                ("loose_E", 4, -1),
                ("T", 7, 1),
                ("W", 8, -1),
            ):
                v = (
                    z[:, 0, :, 0, k]
                    - z[:, 0, :, 1, k]
                    - z[:, 1, :, 0, k]
                    + z[:, 1, :, 1, k]
                ) * (sign / 2)
                metrics[p + label] = v
                if j == 1 and label in ("C", "E"):
                    metrics[mode + "_difference_" + label] = (
                        v - metrics["middle_" + mode + "_" + label]
                    )
                    metrics[p + "pass_" + label] = v * competent
            v = patterns(z)
            for name, val in v.items():
                assert np.array_equal(val.astype(bool), val)
                if name == "full":
                    assert (val <= v["aligned"]).all()
                if name == "reverse":
                    assert (val <= v["mirror"]).all()
                u = p + name
                metrics[u] = val
                counts[u] = dict(
                    per=val.sum(1).astype(int).tolist(),
                    any=int(val.any(0).sum()),
                    every=int(val.all(0).sum()),
                )
                if j == 1:
                    metrics[u + "_pass"] = val * competent
                    counts[u + "_pass"] = dict(
                        per=(val * competent).sum(1).astype(int).tolist(),
                        every=int((val * competent).all(0).sum()),
                    )
        for name in ("C", "E"):
            metrics[group + "_work_minus_direct_" + name] = (
                metrics[group + "_work_" + name] - metrics[group + "_direct_" + name]
            )
    return metrics, counts


def summary(x, seed, draws=10000):
    metrics, counts = vectors(x)
    # All variables on one problem use the same indices.
    names = sorted(metrics)
    z = np.stack([metrics[key] for key in names], axis=-1)
    assert np.isfinite(z).all()
    f, n, d = z.shape
    mat = z.transpose(1, 0, 2).reshape(n, f * d)
    u = np.empty((draws, d), float)
    rng = np.random.default_rng(seed)
    for i in range(0, draws, 160):
        w = min(160, draws - i)
        a = rng.multinomial(n, np.full(n, 1 / n), size=w)
        b = rng.multinomial(f, np.full(f, 1 / f), size=w)
        u[i : i + w] = np.einsum("ij,ijk->ik", b, (a @ mat).reshape(w, f, d)) * (
            100 / (f * n)
        )
    lo, low, h, hi = np.percentile(u, [2.5 / 6, 2.5, 97.5, 100 - 2.5 / 6], axis=0)
    p = 100 * z.mean(1)
    r = {
        k: dict(
            mean=float(p[:, j].mean()),
            fits=p[:, j].tolist(),
            ci95=[float(low[j]), float(h[j])],
            joint=[float(lo[j]), float(hi[j])],
        )
        for j, k in enumerate(names)
    }

    def directed(k):
        return (
            min(r[k + "_C"]["fits"]) > 0
            and min(r[k + "_" + q]["joint"][0] for q in ("C", "E")) > 0
        )

    def inside(k):
        return max(abs(z) for q in ("C", "E") for z in r[k + "_" + q]["joint"]) < 5

    def positive(k):
        return min(r[k + "_" + q]["joint"][0] for q in ("C", "E")) > 0

    checks = dict(
        work=directed("last_work"),
        direct=directed("last_direct"),
        first_work=positive("middle_work"),
        first_small=inside("middle_direct"),
        difference=positive("direct_difference"),
        on_correct=positive("last_direct_pass"),
    )
    checks["missed"] = all(
        checks[k] for k in ("direct", "first_work", "first_small", "difference")
    )
    return dict(n=n, seed=seed, draws=draws, tests=checks, counts=counts, values=r)


def example():
    z = np.zeros((3, 5, 7, 2, 2, 9), np.uint8)
    hit = np.array([1, 0, 1, 1, 0, 1, 0, 1, 0])
    miss = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1])
    z[:] = hit
    for side in range(2):
        z[:, side, :, 0, 1 - side] = miss
        z[:, 2 + side, :, :, 1 - side] = miss

    def get(v):
        return summary(v, 123, draws=125)

    k = get(z)
    assert all(k["tests"].values())
    assert k["values"]["last_direct_pass_E"]["joint"] == [100.0, 100.0]
    assert k["counts"]["last_work_full"]["every"] == 7
    r = get(z[:, [1, 0, 3, 2, 4]])
    assert not r["tests"]["work"] and not r["tests"]["missed"]
    assert r["counts"]["last_work_reverse"]["every"] == 7
    z[1, 0, 0, 1, 0] = miss
    u = summary(z[[1]], 164, draws=100)
    assert u["counts"]["last_direct_aligned_pass"]["every"] == 6
    assert not u["tests"]["first_small"]
    print("Verified paired dependence and competent-case denominators.")


if __name__ == "__main__":
    example()
