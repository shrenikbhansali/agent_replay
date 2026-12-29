"""Paired final-answer practice. Requires NumPy only. See README.md."""

from pathlib import Path
import numpy as np

NAMES = ("WF", "WL", "WDraw", "BareF", "BareL", "VisibleF", "VisibleL")
MEASURES = ("correct", "error", "valid", "last", "last_error", "numeric", "capped")
STUDIES = ("gsm", "svamp", "tab", "asdiv", "singleop", "svamp_one", "tab_single")
SIZES = (247, 181, 496, 568, 417, 270, 137)
PHASES = ("work", "direct")
RECIPES = ("W", "Bare", "Visible")


def measures(x):
    """Fit x student x question x command x correct position x grade."""
    assert (
        x.ndim == 6
        and x.shape[1] == len(NAMES)
        and x.shape[3:] == (2, 2, len(MEASURES))
    )
    assert np.isin(x, [0, 1]).all()
    y = x.astype(float)
    c, e, ok, endval, w, num, cap = np.moveaxis(y, -1, 0)
    assert (
        (c + e <= ok).all()
        and (endval + w <= num).all()
        and (ok <= num).all()
        and (num + cap <= 1).all()
    )
    assert np.array_equal(c, ok * endval) and np.array_equal(e, ok * w)
    out = {}
    for j, phase in enumerate(PHASES):
        for i, name in enumerate(NAMES):
            a = y[:, i, :, j]
            for k, field in enumerate(MEASURES):
                b = a[..., k]
                key = f"{phase}_{name}_{field}"
                out[key] = b.mean(-1)
                if field in ("correct", "error", "last", "last_error"):
                    out[key + "_gap"] = b[..., 0] - b[..., 1]
        for f, suffix, sign in (
            ("correct", "C", 1),
            ("error", "E", -1),
            ("last", "R", 1),
            ("last_error", "T", -1),
        ):
            for treatment in RECIPES:
                first, last = (
                    out[f"{phase}_{treatment}{a}_{f}_gap"] for a in ("F", "L")
                )
                out[f"{phase}_{treatment}_{suffix}"] = sign * (first - last) / 2
            for name, other in (("W", "Visible"), ("Bare", "Visible"), ("W", "Bare")):
                out[f"{phase}_{name}_minus_{other}_{suffix}"] = (
                    out[f"{phase}_{name}_{suffix}"] - out[f"{phase}_{other}_{suffix}"]
                )
            mean = (out[f"{phase}_WF_{f}"] + out[f"{phase}_WL_{f}"]) / 2
            out[f"{phase}_assign_{suffix}"] = mean
            out[f"{phase}_draw_gain_{suffix}"] = out[f"{phase}_WDraw_{f}"] - mean
            for treatment in ("Bare", "Visible"):
                alt = (
                    out[f"{phase}_{treatment}F_{f}"] + out[f"{phase}_{treatment}L_{f}"]
                ) / 2
                out[f"{phase}_{treatment}_mean_{suffix}"] = alt
                out[f"{phase}_{treatment}_gain_{suffix}"] = alt - mean
            if phase == "direct":
                for k in ("W_minus_Visible", "Bare_minus_Visible", "W_minus_Bare"):
                    out[f"attenuation_{k}_{suffix}"] = (
                        out[f"direct_{k}_{suffix}"] - out[f"work_{k}_{suffix}"]
                    )
    return out


def summary(values, seed, draws=0, comparisons=6):
    assert comparisons in (6, 12)
    keys = sorted(values)
    a = np.stack([values[key] for key in keys], axis=-1)
    f, q, p = a.shape
    assert f in (1, 3) and q > 0 and np.isfinite(a).all()
    per = 100 * a.mean(1)
    data = {
        k: dict(mean=float(per[:, j].mean()), fits=per[:, j].tolist())
        for j, k in enumerate(keys)
    }
    if draws:
        assert draws == 10000
        rng = np.random.default_rng(seed)
        z = a.transpose(1, 0, 2).reshape(q, -1)
        samples = np.empty((draws, p))
        for start in range(0, draws, 250):
            mask = rng.multinomial(q, np.full(q, 1 / q), size=250)
            rows = rng.multinomial(f, np.full(f, 1 / f), size=250)
            mat = (mask @ z).reshape(250, f, p)
            samples[start : start + 250] = np.einsum("ijk,ij->ik", mat, rows) * (
                100 / (f * q)
            )
        lo, low, high, hi = np.percentile(
            samples, [2.5 / comparisons, 2.5, 97.5, 100 - 2.5 / comparisons], axis=0
        )
        for j, k in enumerate(keys):
            data[k].update(
                joint=[float(lo[j]), float(hi[j])], ci95=[float(low[j]), float(high[j])]
            )
    return dict(n=q, fits=f, draws=draws, seed=seed, values=data)


def report(arrays, draws=0):
    assert set(arrays) == set(STUDIES)
    out = {}
    for i, (t, n) in enumerate(zip(STUDIES, SIZES, strict=True)):
        x = arrays[t]
        assert x.shape[2] == n
        row = summary(measures(x), 261012 + i, draws)
        if draws:
            flags = {}
            for key in (
                "direct_W",
                "direct_W_minus_Visible",
                "direct_Bare_minus_Visible",
                "work_Visible",
                "attenuation_W_minus_Visible",
                "attenuation_Bare_minus_Visible",
                "direct_Visible",
                "direct_Bare",
                "work_W",
                "work_Bare",
            ):
                a, e = (row["values"][key + "_" + s] for s in ("C", "E"))
                flags[key] = dict(
                    supported=min(a["joint"][0], e["joint"][0]) > 0
                    and min(a["fits"]) > 0,
                    equivalent=all(max(map(abs, sub["joint"])) < 5 for sub in (a, e)),
                )
            row["tests"] = flags
        out[t] = row
    return out


def example():
    # F returns the first proposal, L the second. Under Visible/direct all are right.
    x = np.zeros((1, 7, 4, 2, 2, 7), np.uint8)
    for j, name in enumerate(NAMES):
        for a, phase in enumerate(PHASES):
            for b in (0, 1):
                right = int(
                    name == "WDraw"
                    or (name.startswith("Visible") and phase == "direct")
                    or name.endswith("F") == bool(1 - b)
                )
                x[:, j, :, a, b] = [right, 1 - right, 1, right, 1 - right, 1, 0]
    r = measures(x)
    for key in ("C", "E", "R", "T"):
        assert (r["direct_W_" + key] == 1).all()
        assert (r["direct_Visible_" + key] == 0).all()
        assert (r["work_Visible_" + key] == 1).all()
        assert (r["attenuation_Bare_minus_Visible_" + key] == 1).all()
    assert (r["direct_draw_gain_E"] == -0.5).all()
    assert (r["direct_Visible_gain_C"] == 0.5).all()


if __name__ == "__main__":
    import sys

    example()
    for p in sorted(Path(__file__).parent.glob("practice-*.npz")):
        with np.load(p, allow_pickle=False) as f:
            panels = report(dict(f), 10000 if "--intervals" in sys.argv else 0)
        print(p.name, "W, Bare, Visible. Direct and Work (C, E)")
        for t, rec in panels.items():
            a = rec["values"]
            print(
                t,
                *(
                    round(a[f"{phase}_{k}_{s}"]["mean"], 2)
                    for phase in ("direct", "work")
                    for k in RECIPES
                    for s in ("C", "E")
                ),
            )
            if "tests" in rec:
                print(rec["tests"])
