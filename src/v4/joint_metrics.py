"""Question- and fit-paired analysis of three pairwise balanced displays."""

import numpy as np

try:
    from .forecast_metrics import resample
except ImportError:
    from forecast_metrics import resample

JUDGES = ("ms24", "o332", "phi14", "gr8", "q314", "gemma412")
WRITERS = ("o37", "qwen3")
VIEWS = ("Afirst", "Bfirst", "Random")
ENDPOINTS = ("value", "wrong")
N = {"gsm": (247, 1319), "svamp": (181, 1000), "tab": (496, 5710)}
SEED = 198904


def band(v, f, adjust=False):
    assert v.ndim == 1 and np.isfinite(v).all()
    draws = v[1 + f :]
    out = dict(
        mean=float(v[0]),
        fits=v[1 : f + 1].tolist(),
        ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
    )
    if adjust:
        out["joint"] = np.percentile(draws, [2.5 / 12, 100 - 2.5 / 12]).tolist()
        out["holds"] = bool(f == 3 and min(out["fits"]) > 0 and out["joint"][0] > 0)
    return out


def contrasts(a, f, primary=False):
    assert a.ndim == 2 and a.shape[1] == 3
    x, y, z = a.T
    result = {name: band(col, f) for name, col in zip(VIEWS, a.T, strict=True)}
    for k, values in [
        ("half", (x - y) / 2),
        ("AminusRandom", x - z),
        ("RandomMinusB", z - y),
    ]:
        result[k] = band(values, f, primary)
    return result


def supervision(cubes):
    # For each judge and fit, count the actual orientation by lettering,
    # student orientation and choice of letter. Recalculate the solver's
    # position from which identity had been labeled A.
    f = cubes.shape[0]
    assert f in (1, 3) and cubes.shape == (f, 6, 3, 2, 2, 2, 2)
    assert cubes.dtype.kind in "iu" and (cubes >= 0).all()
    out = {}
    for j, m in enumerate(JUDGES):
        ct = cubes[:, j].astype("i8")
        a = ct.sum(axis=-1)
        assert np.all(ct.sum((2, 3, 4, 5)) == 1136)
        assert np.array_equal(ct.sum(4), np.repeat(ct[:, :1].sum(4), 3, axis=1))
        for axis in (2, 3, 4):
            assert np.all(a.sum(axis) == 284)
        matched = np.zeros((f, 3, 2, 2), int)
        for orientation, label, student, h in np.ndindex(2, 2, 2, 2):
            judge = [0, 1] if not orientation else [1, 0]
            student_list = [0, 1] if not student else [1, 0]
            winning = judge[(label + h) % 2]
            pos = student_list.index(winning)
            matched[:, :, h, pos] += ct[:, :, orientation, label, student, h]
            order = student_list.index(judge[label])
            assert np.all(
                a[:, :, orientation, label, student]
                == [284 * (1 - order), 284 * order, 142]
            )
        delta = matched.sum(3)[..., 0] * 2 - 1136
        observed = matched.sum(2)[..., 0] * 2 - 1136
        assert np.array_equal(delta[:, 0], observed[:, 0])
        assert np.array_equal(-delta[:, 0], observed[:, 1])
        out[m] = dict(
            chosen_by_position=matched.tolist(),
            letter=(delta[:, 0] / 1136).tolist(),
            imbalances=(observed / 1136).tolist(),
        )
    return out


def report(conflict, full, cubes, forecast, shared, b=10000):
    f = cubes.shape[0]
    inputs = supervision(cubes)
    rng = np.random.default_rng(SEED)
    u = rng.multinomial(f, np.full(f, 1 / f), size=b)
    panels = {}
    bytask = []
    for t, (n, size) in N.items():
        v, w = conflict[t], full[t]
        assert v.shape == (n, f, 6, 2, 3, 2, 2) and w.shape == (size, f, 6, 2, 3, 2)
        assert np.all(v.sum(-2) <= 1)
        z = resample(v, u, rng)
        gap = (z[..., 0] - z[..., 1]) * [1, -1]
        bytask.append(gap)
        acc = resample(w, u, rng)
        for j, m in enumerate(JUDGES):
            for r, s in enumerate(WRITERS):
                panel = {
                    key: contrasts(gap[:, j, r, :, k], f)
                    for k, key in enumerate(ENDPOINTS)
                }
                panel["full"] = {}
                for h, name in enumerate(["solver0_first", "solver1_first", "mean"]):
                    x = acc[:, j, r, :, h] if h < 2 else acc[:, j, r].mean(axis=-1)
                    panel["full"][name] = {
                        k: band(a, f)
                        for k, a in zip(
                            (*VIEWS, "gain_vs_A", "gain_vs_B"),
                            [*x.T, x[:, 2] - x[:, 0], x[:, 2] - x[:, 1]],
                            strict=True,
                        )
                    }
                panels["/".join([m, s, t])] = panel
    stack = np.stack(bytask, axis=1)
    pooled = stack.mean(axis=(1, 2))
    summaries = {}
    passed = 0
    for r, s in enumerate(WRITERS):
        summaries[s] = {}
        for k, e in enumerate(ENDPOINTS):
            d = contrasts(pooled[:, r, :, k], f, True)
            summaries[s][e] = d
            passed += sum(
                d[a]["holds"] for a in ("half", "AminusRandom", "RandomMinusB")
            )
    mae = {}
    for e in ENDPOINTS:
        err = {a: [] for a in ("scaled", "zero", "common", "prior_shared")}
        for key, block in panels.items():
            y = block[e]["half"]["mean"]
            pred = forecast["forecasts"][key + "/" + e]
            for a in err:
                v = shared[key][e] if a == "prior_shared" else pred[a]
                err[a].append(abs(v - y))
        mae[e] = {a: float(np.mean(z)) for a, z in err.items()}
    return dict(
        fits=f,
        seed=SEED,
        draws=b,
        inputs=inputs,
        panels=panels,
        primary=summaries,
        passed=passed,
        mae=mae,
    )


def test():
    cubes = np.zeros((3, 6, 3, 2, 2, 2, 2), int)
    for o, ltr, s in np.ndindex(2, 2, 2):
        cubes[:, :, int((o + ltr + s) % 2), o, ltr, s, 0] = 284
        cubes[:, :, 2, o, ltr, s, 0] = 142
    check = supervision(cubes)
    assert check["gr8"]["imbalances"] == [[1, -1, 0]] * 3
    wrong = cubes.copy()
    wrong[:, :, 0, 0, 1, 1, 0] -= 1
    try:
        supervision(wrong)
    except AssertionError:
        pass
    else:
        raise AssertionError("bad cube accepted")
    conflict = {}
    full = {}
    for t, (n, size) in N.items():
        a = conflict[t] = np.zeros((n, 3, 6, 2, 3, 2, 2), "u1")
        a[..., 0, 0, 0] = 1
        a[..., 1, 0, 1] = 1
        a[..., 0, 1, 1] = 1
        a[..., 1, 1, 0] = 1
        full[t] = np.zeros((size, 3, 6, 2, 3, 2), "u1")
    h = {
        m + "/" + s + "/" + t: {e: 100 for e in ENDPOINTS}
        for m in JUDGES
        for s in WRITERS
        for t in N
    }
    forecasts = {
        "forecasts": {
            k + "/" + e: dict(scaled=100, zero=0, common=50)
            for k in h
            for e in ENDPOINTS
        }
    }
    result = report(conflict, full, cubes, forecasts, h, b=50)
    assert result["passed"] == 12 and result["mae"]["wrong"]["prior_shared"] == 0
    assert result["mae"]["value"]["zero"] == 100
    assert result["primary"]["qwen3"]["wrong"]["Bfirst"]["fits"] == [-100.0] * 3
    print("balanced displays, predicted mistakes, gains and paired contrasts verified")


if __name__ == "__main__":
    test()
