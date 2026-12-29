"""Can merely reading a number change responses to a numerical conflict?"""

from pathlib import Path
import numpy as np

PANELS = ("gsm", "svamp", "tab", "asdiv", "singleop", "svamp_one", "tab_single")
N = (247, 181, 496, 568, 417, 270, 137)
SETS = ("W", "Solve16", "Echo16", "Copy16", "SolveAll", "EchoAll", "CopyAll")
HISTORIES = tuple(x + y for x in SETS for y in "FL")
REQUESTS = ("work", "direct")
LINKS = (
    ("Echo16", "Solve16"),
    ("EchoAll", "SolveAll"),
    ("Copy16", "Echo16"),
    ("CopyAll", "EchoAll"),
)


def effects(y):
    assert y.ndim == 6 and y.shape[1] == len(HISTORIES) and y.shape[3:] == (2, 2, 7)
    assert np.isin(y, [0, 1]).all()
    x = y.astype(float)
    c, w, ok, last, wrong, num, capped = np.moveaxis(x, -1, 0)
    assert (
        (c + w <= ok) & (ok <= num) & (last + wrong <= num) & (num + capped <= 1)
    ).all()
    assert np.array_equal(c, last * ok) and np.array_equal(w, wrong * ok)
    z = {}
    for i, h in enumerate(SETS):
        for j, p in enumerate(REQUESTS):
            pair = x[:, 2 * i : 2 * i + 2, :, j]
            name = h + "_" + p + "_"
            for k, key in enumerate(("A", "B", "V", "L", "W", "N", "T")):
                z[name + key] = pair[..., k].mean((1, -1))
            for k, key, s in ((0, "C", 1), (1, "E", -1), (3, "R", 1), (4, "U", -1)):
                gap = pair[..., 0, k] - pair[..., 1, k]
                z[name + key] = s * (gap[:, 0] - gap[:, 1]) / 2
                if h != "W":
                    z[name + "drop" + key] = z["W_" + p + "_" + key] - z[name + key]
            if h != "W":
                z[name + "gain"] = z[name + "A"] - z["W_" + p + "_A"]
                if j == 1:
                    for key in "CE":
                        z[name + "specific" + key] = (
                            z[name + "drop" + key] - z[h + "_work_drop" + key]
                        )
    for a, b in LINKS:
        for k in "CE":
            z[a + "_vs_" + b + "_" + k] = z[a + "_direct_" + k] - z[b + "_direct_" + k]
    return z


def summary(z, seed, draws):
    keys = sorted(z)
    raw = np.stack([z[k] for k in keys], -1)
    fits, q, p = raw.shape
    assert fits in (1, 3) and q and draws in (0, 10000)
    means = 100 * raw.mean(1)
    rec = {
        k: dict(mean=float(means[:, j].mean()), fits=means[:, j].tolist())
        for j, k in enumerate(keys)
    }
    if draws:
        rng = np.random.default_rng(seed)
        samples = np.empty((draws, p))
        flat = raw.transpose(1, 0, 2).reshape(q, -1)
        for start in range(0, draws, 200):
            a = rng.multinomial(q, np.full(q, 1 / q), size=200)
            b = rng.multinomial(fits, np.full(fits, 1 / fits), size=200)
            vals = (a @ flat).reshape(200, fits, p)
            samples[start : start + 200] = (
                100 * np.einsum("ij,ijk->ik", b, vals) / (fits * q)
            )
        limits = np.percentile(samples, [2.5 / 18, 2.5, 97.5, 100 - 2.5 / 18], axis=0)
        for j, k in enumerate(keys):
            lo, left, right, hi = limits[:, j]
            rec[k].update(
                joint=[float(lo), float(hi)], ci95=[float(left), float(right)]
            )
    return rec


def panel(y, seed, draws):
    z = summary(effects(y), seed, draws)
    tests = {}

    def both(key):
        return all(z[key + k]["joint"][0] > 0 for k in "CE")

    def within(key):
        return all(max(map(abs, z[key + k]["joint"])) < 5 for k in "CE")

    for arm in SETS[1:]:
        label = arm + "_direct_"
        drop = label + "drop"
        c, e = (z[drop + k]["mean"] for k in "CE")
        tests[arm] = dict(screen=min(c, e) > 0 and max(c, e) > 5)
        if draws:
            tests[arm].update(
                selective=both(drop)
                and both(arm + "_work_")
                and both(label + "specific")
                and min(z[drop + "C"]["fits"]) > 0
                and z[label + "gain"]["joint"][0] > -2,
                near=within(label),
                gain=z[label + "gain"]["joint"][0] > -2,
            )
    if draws:
        for a, b in LINKS:
            key = a + "_vs_" + b
            tests[key] = dict(
                positive=both(key + "_") and min(z[key + "_C"]["fits"]) > 0,
                near=within(key + "_"),
            )
    return dict(n=y.shape[2], fits=y.shape[0], seed=seed, values=z, tests=tests)


def report(arrays, draws=0):
    assert set(arrays) == set(PANELS)
    out = {}
    for j, t in enumerate(PANELS):
        assert arrays[t].shape[2] == N[j]
        out[t] = panel(arrays[t], 294150 + j, draws)
    decisions = {}
    for k in out["asdiv"]["tests"]:
        decisions[k] = {
            u: sum(out[t]["tests"][k][u] for t in PANELS[3:6]) >= 2
            for u in out["asdiv"]["tests"][k]
        }
    return dict(
        panels=out,
        decision=decisions,
        advance=any(decisions[k]["screen"] for k in SETS[1:] if k != "SolveAll"),
    )


def example():
    y = np.zeros((1, len(HISTORIES), 19, 2, 2, 7), np.uint8)
    for i, name in enumerate(HISTORIES):
        for j in (0, 1):
            for k in (0, 1):
                correct = int(
                    (name.startswith("Echo") and j == 1)
                    or (name.endswith("F") == bool(1 - k))
                )
                y[:, i, :, j, k] = [correct, 1 - correct, 1, correct, 1 - correct, 1, 0]
    z = panel(y, 12, 10000)
    for arm in SETS[1:]:
        assert z["tests"][arm]["selective"] == arm.startswith("Echo")
        assert z["tests"][arm]["near"] == arm.startswith("Echo")
        assert z["tests"][arm]["gain"]
    assert z["tests"]["CopyAll_vs_EchoAll"]["positive"]
    result = effects(y)
    switched = effects(y[:, :, :, :, ::-1, :])
    for key in ("EchoAll_work_C", "W_work_C", "W_direct_C", "EchoAll_direct_specificE"):
        assert (result[key] == 1).all() and np.array_equal(result[key], -switched[key])


if __name__ == "__main__":
    import sys

    example()
    for path in sorted(Path(__file__).parent.glob("format-*.npz")):
        with np.load(path, allow_pickle=False) as f:
            rec = report(dict(f), 10000 if "--intervals" in sys.argv else 0)
        print(path.name, rec["decision"])
        for t, x in rec["panels"].items():
            print(t, *[round(x["values"][h + "_direct_C"]["mean"], 1) for h in SETS])
