"""Recompute contributions of two kinds of demonstrations using only binary outcomes."""

from pathlib import Path
from hashlib import sha256
from argparse import ArgumentParser
import json
import numpy as np

BASE = Path(__file__).resolve().parent
TASKS = ("gsm", "svamp", "tab", "asdiv", "singleop", "svamp_one")
LENGTHS = (247, 181, 496, 568, 417, 270)
MID = ("o37", "qwen3")
ARMS = ("Linked", "FreshTies", "FreshSingles", "Independent")
DRAW = 10000
SEED = 201702


def audit(log):
    # [case, pass 0 / pass 1 / teacher top / fresh top / accepted index or -1 / retained]
    assert log.shape == (1804, 6) and (log[:, :4] >= 0).all() and (log <= 1).all()
    x, y, a, b, r, k = log.astype(int).T
    assert (k >= 0).all() and (r >= -1).all()
    assert (x + y >= 1).all() and (x + y == 2).sum() == 1036
    assert ((r < 0) | (r == 0) & (x == 1) | (r == 1) & (y == 1)).all()
    assert ((k == 0) | (r >= 0)).all() and k.sum() == (r >= 0).sum() // 16 * 16
    ans = {}
    single = x + y == 1
    for name, mask in (
        ("tie", ~single),
        ("single", single),
        ("first", single & (a == y)),
        ("second", single & (a != y)),
    ):
        kept = mask & (k == 1)
        good = mask & (r >= 0)
        ans[name] = {
            key: int(value.sum())
            for key, value in dict(
                asked=mask,
                passed=good,
                used=kept,
                first=kept & (a == r),
                fresh_first=kept & (b == r),
                passed_first=good & (a == r),
                passed_fresh_first=good & (b == r),
            ).items()
        }
    assert ans["first"]["used"] == ans["single"]["first"]
    return ans


def boot(rng, n):
    b = rng.integers(n, size=(DRAW, n))
    b += n * np.arange(DRAW)[:, None]
    return np.bincount(b.ravel(), minlength=DRAW * n).reshape(DRAW, n) / n


def measure(x):
    # [...,history,display,order,score], one row per fit
    g = (x[..., 0, :] - x[..., 1, :]) * np.array([1.0, -1.0])
    t = (g[..., 0, :, :] - g[..., 1, :, :]) / 2
    a, b, c, d = [t[..., j, :] for j in range(4)]
    u = (a - b + c - d) / 2
    v = (a - c + b - d) / 2
    assert np.allclose(u + v, a - d) and np.allclose(u - v, c - b)
    out = {name: t[..., j, :] for j, name in enumerate(ARMS)}
    out.update(
        tie=u,
        single=v,
        difference=c - b,
        interaction=a - b - c + d,
        abs_linked=np.abs(a),
        abs_fresh=np.abs(d),
        attenuation=np.abs(a) - np.abs(d),
    )
    # Keep the order producing the lower cell mean fixed for that entire fit and lettering.
    p = x[..., 0]
    for fn, name in ((np.min, "low"), (np.mean, "avg"), (np.max, "high")):
        v = fn(p, axis=-1)
        out[name + "_linked"] = v[..., 0]
        out[name + "_fresh"] = v[..., 3]
        out[name + "_gain"] = v[..., 3] - v[..., 0]
    return out


def interval(v, x):
    q = np.quantile(x, [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6])
    return dict(
        fits=v.tolist(), mean=float(v.mean()), ci95=q[:2].tolist(), joint=q[2:].tolist()
    )


def test(raw, w, counts):
    # raw: fit,history,display,item,instruction,order,grade
    assert raw.dtype == np.uint8 and raw.max() <= 1
    assert (raw[..., 0] + raw[..., 1] <= raw[..., 2]).all()
    assert (raw[..., 7:] <= raw[..., :2]).all()
    x = raw[:, :, :, :, 0, :, :2].transpose(3, 0, 1, 2, 4, 5).astype(float) * 100
    full = measure(x.mean(0))
    byquestion = (counts @ x.reshape(len(x), -1)).reshape((DRAW,) + x.shape[1:])
    draws = measure(byquestion)
    estimates = {}
    for k, val in full.items():
        mix = (w[..., None] * draws[k]).sum(1)
        cols = (
            ("AB", "BA")
            if k.startswith(("avg_", "low_", "high_"))
            else ("acc", "error")
        )
        estimates[k] = {
            name: interval(val[:, j], mix[:, j]) for j, name in enumerate(cols)
        }
    a = estimates["difference"]
    ok = min(a["acc"]["fits"]) > 0 and min(t["joint"][0] for t in a.values()) > 0
    return dict(estimates=estimates, meets=bool(ok))


def analyze(arrays):
    rng = np.random.default_rng(SEED)
    w = boot(rng, 3)
    counts = [boot(rng, n) for n in LENGTHS[:3]]
    tables = {}
    history = {}
    total = {}
    for m in MID:
        log = arrays[m]["assignments"]
        assert log.shape == (3, 2, 1804, 6)
        assert np.array_equal(log[:, 0, :, :4], log[:, 1, :, :4])
        history[m] = [[audit(z) for z in pair] for pair in log]
        tables[m] = {}
        for j, t in enumerate(TASKS):
            x = arrays[m][t]
            assert x.shape == (3, 2, 4, LENGTHS[j], 2, 2, 9)
            if j < 3:
                tables[m][t] = test(x, w, counts[j])
        total[m] = sum(v["meets"] for v in tables[m].values())
    return dict(
        seed=SEED,
        draws=DRAW,
        counts=total,
        meets=min(total.values()) >= 2,
        panels=tables,
        history=history,
    )


def toy():
    # Only redrawing ties matters, with complete success on formerly preferred sides.
    x = np.zeros((2, 4, 2, 2), float) + 50.0
    for h in (0, 1):
        for i in (0, 2):
            x[h, i, h] = [100.0, 0.0]
            x[h, i, 1 - h] = [0.0, 100.0]
    a = measure(x)
    assert np.all(a["tie"] == 100) and np.all(a["single"] == 0)
    assert np.all(a["low_gain"] == 50) and np.all(a["avg_gain"] == 0)
    b = measure(x[:, [0, 2, 1, 3]])
    assert np.all(b["difference"] == -100)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--write", type=Path)
    args = ap.parse_args()
    toy()
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        value, k = line.split()
        assert (
            k == Path(k).name and sha256((BASE / k).read_bytes()).hexdigest() == value
        )
    a = {}
    for m in MID:
        with np.load(BASE / (m + ".npz"), allow_pickle=False) as f:
            a[m] = dict(f)
    result = analyze(a)
    for m in MID:
        for t, p in result["panels"][m].items():
            print(
                m,
                t,
                [
                    round(p["estimates"][k]["acc"]["mean"], 2)
                    for k in (*ARMS, "tie", "single", "difference")
                ],
            )
    print("passes", result["counts"])
    if args.write:
        args.write.write_text(
            json.dumps(result, sort_keys=True, allow_nan=False) + "\n"
        )
