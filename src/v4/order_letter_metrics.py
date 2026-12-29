"""Letter effects when judge and student share, reverse or redraw an order.

Binary responses on question, fit, judge, student, lettering, display rule
and (outcome on conflicts), order. Full evaluations contain all questions.
Only the 12 directional aggregate intervals are family adjusted.
"""

import numpy as np

try:
    from .forecast_metrics import resample
except ImportError:
    from forecast_metrics import resample

JUDGES = ("ms24", "o332", "phi14", "gr8", "q314", "gemma412")
WRITERS = ("o37", "qwen3")
ARMS = ("AB", "BA")
VIEWS = ("Shared", "Crossed", "Independent")
ENDPOINTS = ("value", "wrong")
N = {"gsm": (247, 1319), "svamp": (181, 1000), "tab": (496, 5710)}
SEED = 196109


def effects(z):
    # Outcome 0 = correct. Outcome 1 = predicted mistake.
    # Last dimension indexes correct first, then correct second.
    g = (z[..., 0] - z[..., 1]) * np.array([1.0, -1.0])
    return g, (g[..., 0, :, :] - g[..., 1, :, :]) / 2


def band(series, n, primary=False):
    assert series.ndim == 1 and np.isfinite(series).all()
    result = dict(
        mean=float(series[0]),
        fits=series[1 : 1 + n].tolist(),
        ci95=np.percentile(series[1 + n :], [2.5, 97.5]).tolist(),
    )
    if primary:
        result["joint"] = np.percentile(
            series[1 + n :], [2.5 / 12, 100 - 2.5 / 12]
        ).tolist()
    return result


def report(conflict, full, predictions, b=10000):
    n = conflict["gsm"].shape[1]
    assert n in (1, 3)
    rng = np.random.default_rng(SEED)
    u = rng.multinomial(n, np.full(n, 1 / n), size=b)
    panel = {}
    shifts = []
    costs = []
    for task, (c, a) in N.items():
        v, w = conflict[task], full[task]
        assert v.shape == (c, n, 6, 2, 2, 3, 2, 2) and w.shape == (a, n, 6, 2, 2, 3, 2)
        assert (v.sum(-2) <= 1).all()
        g, t = effects(resample(v, u, rng))
        all_scores = resample(w, u, rng).mean(-1)
        gain = all_scores[..., 2] - all_scores[..., 0]
        shifts.append(t)
        costs.append(gain)
        for j, m in enumerate(JUDGES):
            for r, s in enumerate(WRITERS):
                cell = {}
                for k, view in enumerate(VIEWS):
                    q = {}
                    for e, outcome in enumerate(ENDPOINTS):
                        q[outcome] = dict(
                            T=band(t[:, j, r, k, e], n),
                            **{
                                arm: band(g[:, j, r, h, k, e], n)
                                for h, arm in enumerate(ARMS)
                            },
                        )
                    q["accuracy"] = {
                        arm: band(all_scores[:, j, r, h, k], n)
                        for h, arm in enumerate(ARMS)
                    }
                    cell[view] = q
                cell["gain"] = {
                    arm: band(gain[:, j, r, h], n) for h, arm in enumerate(ARMS)
                }
                panel["/".join([m, s, task])] = cell
    # (estimate/draw, judge, student, dataset, view, endpoint)
    y = np.stack(shifts, 3)
    cost = np.stack(costs, 3)
    assert y.shape == (1 + n + b, 6, 2, 3, 3, 2) and cost.shape == (
        1 + n + b,
        6,
        2,
        3,
        2,
    )

    def mean(x):
        return x.mean((1, 2, 3))

    sets = {}
    for a, j in (
        ("panel", slice(None)),
        ("original", slice(0, 2)),
        ("further", slice(2, None)),
    ):
        for d, r in (
            ("both", slice(None)),
            ("o37", slice(0, 1)),
            ("qwen3", slice(1, 2)),
        ):
            key = a + "/" + d
            primary = key == "panel/both"
            row = {}
            for e, outcome in enumerate(ENDPOINTS):
                s, x, f = [y[:, j, r, :, k, e] for k in range(3)]
                what = dict(
                    S=s,
                    X=x,
                    F=f,
                    interaction=(s - x) / 2,
                    asymmetry=(s + x) / 2,
                    abs_S=abs(s),
                    abs_X=abs(x),
                    abs_F=abs(f),
                    reduction=abs(s) - abs(f),
                    half=abs(s) / 2 - abs(f),
                )
                fields = {
                    k: band(
                        mean(z),
                        n,
                        primary and k in ("S", "X", "interaction", "reduction", "half"),
                    )
                    for k, z in what.items()
                }
                delta = np.round(abs(s[0]) - abs(f[0]), 10)
                fields["worse"] = int((delta < 0).sum())
                fields["tie"] = int((delta == 0).sum())
                fields["n"] = int(delta.size)
                row[outcome] = fields
            row["gain"] = {
                arm: band(mean(cost[:, j, r, :, h]), n, primary)
                for h, arm in enumerate(ARMS)
            }
            row["max_loss"] = max(0.0, float(-np.min(cost[0, j, r])))
            sets[key] = row
    base = sets["panel/both"]
    criteria = {}
    for out in ENDPOINTS:
        w = base[out]
        criteria[out] = dict(
            reversal=w["S"]["joint"][0] > 0
            and w["X"]["joint"][1] < 0
            and w["interaction"]["joint"][0] > 0
            and min(w["interaction"]["fits"]) > 0
            and all(
                sets[k + "/" + r][out]["interaction"]["mean"] > 0
                for k in ("original", "further")
                for r in WRITERS
            ),
            reduction=w["reduction"]["joint"][0] > 0
            and min(w["reduction"]["fits"]) > 0,
            half=w["half"]["joint"][0] > 0,
        )
    decision = {
        k: all(criteria[q][k] for q in ENDPOINTS)
        for k in ("reversal", "reduction", "half")
    }
    decision["no_cost"] = all(v["joint"][0] > -1 for v in base["gain"].values())
    decision["useful"] = decision["no_cost"] and decision["reduction"]
    decision["half"] &= decision["reduction"]
    mae = {}
    for e, out in enumerate(ENDPOINTS):
        pred = np.array(
            [
                [
                    [
                        [
                            predictions["forecasts"]["/".join((m, r, t, out))][key]
                            for t in N
                        ]
                        for r in WRITERS
                    ]
                    for m in JUDGES[2:]
                ]
                for key in ("scaled", "common")
            ]
        )
        s, x, f = [y[:, 2:, :, :, k, e] for k in range(3)]
        mae[out] = {
            k: band(mean(np.abs(difference)), n)
            for k, difference in dict(
                reverse_scaled=x + pred[0],
                reverse_mean=x + pred[1],
                reverse_same=x + s,
                reverse_zero=x,
                fresh_zero=f,
                fresh_scaled=f - pred[0],
            ).items()
        }
    return dict(
        judges=list(JUDGES),
        fits=n,
        seed=SEED,
        draws=b,
        panel=panel,
        groups=sets,
        criteria=criteria,
        decision=decision,
        mae=mae,
    )


def test():
    import numpy as np

    models = JUDGES[2:]
    fake = {
        "forecasts": {
            "/".join((m, r, t, e)): dict(scaled=80, common=45)
            for m in models
            for r in WRITERS
            for t in N
            for e in ENDPOINTS
        }
    }
    # AB correct first, BA correct second. Crossed reverses. Fresh is
    # equally good regardless of which expression is correct. All methods
    # agree in average competency on the full evaluation.
    for n in (1, 3):
        c, f = {}, {}
        for t, (count, a) in N.items():
            v = c[t] = np.zeros((count, n, 6, 2, 2, 3, 2, 2), np.uint8)
            for label in (0, 1):
                for display in (0, 1):
                    for e in (0, 1):
                        v[:, :, :, :, label, display, e, label ^ display ^ e] = 1
                v[:, :, :, :, label, 2, 0, :] = 1
            f[t] = np.zeros((a, n, 6, 2, 2, 3, 2), np.uint8)
            f[t][:, :, :, :, :, :, 0] = 1
        rec = report(c, f, fake, 32)
        assert all(rec["decision"].values())
        for e in ENDPOINTS:
            p = rec["groups"]["panel/both"][e]
            assert p["S"]["mean"] == 100 and p["X"]["mean"] == -100
            assert p["reduction"]["mean"] == 100 and not p["worse"]
            assert rec["mae"][e]["reverse_scaled"]["mean"] == 20
        # Equal and opposite residuals can mask a complete lack of benefit.
        for v in c.values():
            v[:, :, :3, :, :, 2] = v[:, :, :3, :, :, 0]
            v[:, :, 3:, :, :, 2] = v[:, :, 3:, :, :, 1]
        for v in f.values():
            v[:, :, :, :, 0, 2, :] = 0
        u = report(c, f, fake, 32)
        assert u["groups"]["panel/both"]["wrong"]["F"]["mean"] == 0
        assert u["decision"]["reversal"]
        assert not any(
            u["decision"][p] for p in ("no_cost", "useful", "reduction", "half")
        )
    print("verified order, sign, cancellation, interval and cost tests")


if __name__ == "__main__":
    test()
