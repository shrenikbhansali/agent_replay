"""Prospective tests of the change in errors from a judge's hidden labels.

Pure NumPy. Arrays for each task have shape (question, fit, judge, writer,
letter assignment, outcome[, display]); initially no averaging over fits.
All effects are in percentage points. Ordering and coverage are fractions.
"""

import numpy as np

ENDPOINTS = ("value", "wrong")
ARMS = ("AB", "BA")
BASES = ("scaled", "zero", "full", "common", "observed")
MODELS = BASES + ("hindsight",)
TASKS = ("gsm", "svamp", "tab")
READERS = ("o37", "qwen3")


def resample(z, u, rng):
    n, f, *shape = z.shape
    assert f in (1, 3) and f == u.shape[1] and np.isin(z, [0, 1]).all()
    b = len(u)
    # Include the observed average and every single fit before the draws.
    ans = np.empty((b + f + 1, *shape), float)
    ans[0] = z.mean((0, 1))
    ans[1 : f + 1] = z.mean(0)
    p = np.full(n, 1 / n)
    table = z.reshape(n, -1).astype(float)
    for i in range(0, b, 144):
        y = u[i : i + 144]
        weights = rng.multinomial(n, p, size=len(y))
        vals = (weights @ table).reshape(len(y), f, -1)
        ans[1 + f + i : 1 + f + i + len(y)] = (
            np.einsum("ij,ijk->ik", y, vals) / (n * f)
        ).reshape(len(y), *shape)
    return 100 * ans


def band(v, f, adjust=False):
    assert v.ndim == 1 and len(v) > f + 1 and np.isfinite(v).all()
    d = v[1 + f :]
    s = dict(
        mean=float(v[0]),
        fits=v[1 : 1 + f].tolist(),
        ci95=np.percentile(d, [2.5, 97.5]).tolist(),
    )
    if adjust:
        s["adjusted"] = np.percentile(d, [2.5 / 24, 100 - 2.5 / 24]).tolist()
    return s


def levels(z, f):
    assert z.shape[1:] == (2, 2)
    a, b = z.transpose(1, 0, 2)
    out = {}
    for k, op in (("average", np.mean), ("lower", np.min)):
        x, y = op(a, axis=-1), op(b, axis=-1)
        out["AB_" + k] = band(x, f)
        out["BA_" + k] = band(y, f)
        out[k + "_change"] = band(y - x, f)
    for i, k in enumerate(ARMS):
        for j in range(2):
            out[k + "_" + str(j)] = band(z[:, i, j], f)
    return out


def diagnostics(y, pred):
    # (sample, benchmark, writer, judge), including leave-out hindsight.
    assert y.shape[1:] == (3, 2, 4)
    guess = {k: np.broadcast_to(v, y.shape) for k, v in pred.items()}
    guess["hindsight"] = (y.sum(-1, keepdims=True) - y) / 3
    lo, hi = np.triu_indices(4, k=1)

    def sg(w):
        return np.sign(np.round(w[..., lo] - w[..., hi], 11))

    actual = sg(y)
    out = {}
    for k, p in guess.items():
        qual = (1 + sg(p) * actual) / 2
        op = {"mae": np.abs(y - p).mean(-1), "ranking": qual.mean(-1)}
        for label, d in (("max", 1), ("min", -1)):
            # Break prediction ties uniformly; fully flat predictors are random.
            x = d * y
            top = np.round(p * d, 11) == np.round(p * d, 11).max(-1, keepdims=True)
            op[label + "_regret"] = x.max(-1) - (x * top).sum(-1) / top.sum(-1)
        op["regret"] = op["max_regret"] + op["min_regret"]
        out[k] = op
    return out


def evaluate(y, pred, f):
    stats = diagnostics(y, pred)
    record = {}
    for key, r in (
        ("combined", slice(None)),
        ("o37", slice(0, 1)),
        ("qwen3", slice(1, 2)),
    ):

        def proj(x):
            return x[:, :, r].mean((1, 2))

        cells = {}
        for k, data in stats.items():
            cell = {}
            for label, x in data.items():
                cell[label] = band(proj(x), f)
                better = (stats["scaled"][label] - x) * (
                    1 if label == "ranking" else -1
                )
                cell["gain_" + label] = band(proj(better), f)
            cells[k] = cell
        record[key] = cells
    joint = record["combined"]
    criteria = dict(
        mae=all(joint[k]["gain_mae"]["mean"] > 0 for k in BASES[1:]),
        improvement=joint["common"]["gain_mae"]["ci95"][0] > 0,
        ranks=all(
            record[k]["scaled"]["ranking"]["mean"] >= 2 / 3 - 1e-12 for k in READERS
        ),
    )
    return dict(results=record, criteria=criteria, passes=all(criteria.values()))


def study(data, frozen, judges, n, primary=True, seed=187164, b=10000):
    assert n in (1, 3) and len(judges) == (4 if primary else 2)
    assert not primary or list(judges) == frozen["held"]
    rng = np.random.default_rng(seed)
    u = rng.multinomial(n, np.full(n, 1 / n), size=b)
    records = {}
    gaps = []
    whole = None
    total = 0
    for t in TASKS:
        values, full = data[t]
        expected = (n, len(judges), 2, 2, 2)
        assert values.shape[1:] == (*expected, 2) and full.shape[1:] == expected
        assert (values.sum(-2) <= 1).all()
        z = resample(values, u, rng)
        q = resample(full, u, rng)
        # Last two columns are (outcome, whether correct appears second).
        g = (z[..., 0] - z[..., 1]) * np.array([1.0, -1.0])
        gaps.append(g)
        whole = q * len(full) if whole is None else whole + q * len(full)
        total += len(full)
        for j, m in enumerate(judges):
            for r, reader in enumerate(READERS):
                key = "/".join([m, reader, t])
                result = {"levels": levels(q[:, j, r], n)}
                for e, label in enumerate(ENDPOINTS):
                    a, c = g[:, j, r, :, e].T
                    h = (a - c) / 2
                    forecast = frozen["forecasts"][key + "/" + label]
                    result[label] = dict(
                        AB=band(a, n),
                        BA=band(c, n),
                        H=band(h, n, True),
                        expected=forecast,
                        residual=band(h - forecast["scaled"], n, True),
                    )
                records[key] = result
    all_levels = {
        m + "/" + reader: levels(whole[:, j, r] / total, n)
        for j, m in enumerate(judges)
        for r, reader in enumerate(READERS)
    }
    tests = {}
    if primary:
        g = np.stack(gaps, 1)  # sample task judge reader assignment outcome
        for e, label in enumerate(ENDPOINTS):
            y = (g[..., 0, e] - g[..., 1, e]).transpose(0, 1, 3, 2) / 2
            z = {
                k: np.array(
                    [
                        [
                            [
                                records["/".join([m, r, t])][label]["expected"][k]
                                for m in judges
                            ]
                            for r in READERS
                        ]
                        for t in TASKS
                    ]
                )
                for k in BASES
            }
            tests[label] = evaluate(y, z, n)
    return dict(
        fits=n,
        seed=seed,
        draws=b,
        judges=list(judges),
        primary=primary,
        panels=records,
        n=total,
        all_levels=all_levels,
        tests=tests,
        success=all(k["passes"] for k in tests.values()) if primary else None,
    )


def example():
    sh = (1, 3, 2, 4)
    y = np.broadcast_to(np.array([1.0, 5.0, 9.0, 17.0]), sh)
    tr = {k: (y[0] if k == "scaled" else y[0] * 0 + 8) for k in BASES}
    s = diagnostics(y, tr)
    for k in ("mae", "regret"):
        assert np.all(s["scaled"][k] == 0) and np.all(s["common"][k] > 0)
    assert (s["scaled"]["ranking"] == 1).all() and (
        s["hindsight"]["ranking"] == 0
    ).all()
    assert (s["common"]["ranking"] == 0.5).all() and (s["common"]["regret"] == 16).all()
    assert (diagnostics(y * 0, tr)["scaled"]["ranking"] == 0.5).all()
    data = {}
    rng = np.random.default_rng(13)
    doc = {"held": list("abcd"), "forecasts": {}}
    for k, t in enumerate(TASKS):
        p = 23 - k
        z = np.zeros((p, 3, 4, 2, 2, 2, 2), np.uint8)
        for j, m in enumerate(doc["held"]):
            z[: j + 1, :, j, :, 0, 0, 0] = 1
            z[: j + 1, :, j, :, 0, 1, 1] = 1
            z[: j + 1, :, j, :, 1, 1, 0] = 1
            z[: j + 1, :, j, :, 1, 0, 1] = 1
            for r in READERS:
                for e in ENDPOINTS:
                    doc["forecasts"][f"{m}/{r}/{t}/{e}"] = {
                        b: (100 * (j + 1) / p if b == "scaled" else 0) for b in BASES
                    }
        data[t] = (z, rng.integers(0, 2, size=(40, 3, 4, 2, 2, 2)))
    s = study(data, doc, doc["held"], 3, b=500)
    for e in ENDPOINTS:
        assert np.isclose(s["panels"]["b/o37/gsm"][e]["H"]["mean"], 200 / 23)
        x = s["tests"][e]["results"]["combined"]["scaled"]
        assert (
            x["ranking"]["mean"] == 1
            and abs(x["mae"]["mean"]) < 1e-10
            and abs(x["regret"]["mean"]) < 1e-10
        )
    return "verified"


if __name__ == "__main__":
    print(example())
