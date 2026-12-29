"""An ordinary one-response filter. All scores from binary, paired grade flags."""

from pathlib import Path
import numpy as np

try:
    from .practice_metrics import summary, STUDIES, SIZES
except ImportError:
    from practice_metrics import summary, STUDIES, SIZES

ARMS = ("Linked", "Independent")
SIGN = (
    ("C", 0, 1),
    ("E", 1, -1),
    ("P", 2, 1),
    ("W", 3, -1),
    ("V", 4, 1),
    ("U", 6, 1),
    ("T", 7, -1),
)
TASKS = STUDIES[:6]


def measures(z):
    """Fit x policy x display linkage x question x instruction x position x grade."""
    assert (
        z.ndim == 7
        and z.shape[1] in (1, 2)
        and z.shape[2] == 2
        and z.shape[4:] == (2, 2, 9)
    )
    assert np.isin(z, [0, 1]).all()
    x = z.astype(float)
    assert np.all(x[..., 0] + x[..., 1] <= x[..., 4]) and np.all(
        x[..., 4] + x[..., 5] <= 1
    )
    assert np.all(x[..., 2:4] <= x[..., :2])
    assert np.all(x[..., 6:8] <= x[..., :2]) and np.all(
        x[..., 6] + x[..., 7] <= x[..., 8]
    )
    assert np.array_equal(x[:, :, :, :, 1, :, :2], x[:, :, :, :, 1, :, 2:4])
    assert np.array_equal(x[:, :, :, :, 1, :, :2], x[:, :, :, :, 1, :, 6:8])
    out = {}
    for j, mode in enumerate(("work", "direct")):
        for k, idx, sign in SIGN:
            a = x[:, :, :, :, j, :, idx]
            average = a.mean(-1)
            gap = sign * (a[..., 0] - a[..., 1])
            policies = ("F", "L") if z.shape[1] == 2 else ("stock",)
            for p, policy in enumerate(policies):
                for r, arm in enumerate(ARMS):
                    out[f"{mode}_{policy}_{arm}_{k}"] = gap[:, p, r]
                    out[f"{mode}_{policy}_{arm}_mean_{k}"] = average[:, p, r]
                out[f"{mode}_{policy}_delta_{k}"] = gap[:, p, 0] - gap[:, p, 1]
                out[f"{mode}_{policy}_gain_{k}"] = average[:, p, 1] - average[:, p, 0]
            for name in (*ARMS, "delta"):
                if len(policies) == 2:
                    total = (
                        out[f"{mode}_F_{name}_{k}"] - out[f"{mode}_L_{name}_{k}"]
                    ) / 2
                else:
                    total = out[f"{mode}_stock_{name}_{k}"]
                out[f"{mode}_{name}_{k}"] = total
            assert np.array_equal(
                out[f"{mode}_delta_{k}"],
                out[f"{mode}_Linked_{k}"] - out[f"{mode}_Independent_{k}"],
            )
            for r, arm in enumerate(ARMS):
                out[f"{mode}_{arm}_mean_{k}"] = average[:, :, r].mean(1)
            out[f"{mode}_gain_{k}"] = average[:, :, 1].mean(1) - average[:, :, 0].mean(
                1
            )
    return out


def report(arrays, draws=0):
    assert set(arrays) == set(TASKS)
    panels = {}
    stock = arrays["gsm"].shape[1] == 1
    signs = (1, -1) if stock else (1,)
    for j, t in enumerate(TASKS):
        z = arrays[t]
        assert (z.shape[1] == 1) == stock and z.shape[3] == SIZES[j]
        row = summary(measures(z), 267018 + j, draws, 12 if stock else 6)
        c, e = (row["values"]["work_delta_" + k] for k in ("C", "E"))
        row["direction"] = next(
            (
                s
                for s in signs
                if min(s * c["mean"], s * e["mean"]) > 0
                and max(s * c["mean"], s * e["mean"]) > 3
            ),
            0,
        )
        if draws:
            row["supported"] = next(
                (
                    s
                    for s in signs
                    if min(s * v for rec in (c, e) for v in rec["joint"]) > 0
                    and min(s * v for v in c["fits"]) > 0
                ),
                0,
            )
        panels[t] = row
    decision = {}
    for key in ("direction", "supported") if draws else ("direction",):
        decision[key] = next(
            (s for s in signs if sum(panels[t][key] == s for t in TASKS[:3]) >= 2), 0
        )
    return dict(panels=panels, decision=decision, advance=bool(decision["direction"]))


def example():
    z = np.zeros((1, 2, 2, 3, 2, 2, 9), np.uint8)
    for p in (0, 1):
        for arm in (0, 1):
            for pos in (0, 1):
                correct = int(bool(arm) or p == pos)
                z[:, p, arm, :, :, pos] = [
                    correct,
                    1 - correct,
                    correct,
                    1 - correct,
                    1,
                    0,
                    correct,
                    1 - correct,
                    1,
                ]
    for block, sign in ((z, 1), (z[:, :1], 1), (z[:, 1:], -1)):
        r = measures(block)
        for k in ("C", "E", "P", "W"):
            assert (r["work_delta_" + k] == sign).all()
            assert (r["work_Independent_" + k] == 0).all()
        assert (r["direct_gain_C"] == 0.5).all()


if __name__ == "__main__":
    import sys

    example()
    for path in sorted(Path(__file__).parent.glob("logged-*.npz")):
        with np.load(path, allow_pickle=False) as f:
            x = report(dict(f), 10000 if "--intervals" in sys.argv else 0)
        print(path.name, x["decision"])
        for t, p in x["panels"].items():
            v = p["values"]
            print(
                t,
                *(
                    round(v["work_" + a + "_" + k]["mean"], 2)
                    for a in ("Linked", "Independent", "delta")
                    for k in ("C", "E")
                ),
            )
