"""Analyze once every planned B1 cell has exactly one valid fit. Use all failures in the registry."""

from common import *
from confirm import assignments, freeze
from pilot_analysis import aligned
from lock import tier
import numpy as np, sys
from collections import Counter


def f1(r, y):
    a = normalize(y).split()
    scores = []
    for x in r["gold"]:
        b = normalize(x).split()
        overlap = sum((Counter(a) & Counter(b)).values())
        scores.append(
            2 * overlap / (len(a) + len(b))
            if overlap
            else float(a == b and bool(y.strip()))
        )
    return max(scores)


def evaluate(commit):
    z = freeze(commit)
    train = read(D / "collect_B_8175119.gz")
    test = get("B", "reserve")[: z["n"]]
    a = z["arms"]
    s = z["seeds"]
    points = np.empty((len(a), len(s), 2, len(test)))
    fuzzy = np.zeros_like(points)
    receipts = {}
    changed = []
    runs = {}
    for j, seed in enumerate(s):
        for i, arm in enumerate(a):
            (path,) = D.glob(f"B1_{arm}_{seed}_*.gz")
            z0 = read(path)
            h = z0["info"]
            assert h["lock"] == commit and h["seed"] == seed and h["arm"] == arm
            runs[h["job"]] = [sha(path.read_bytes()), h["seconds"], h["changed_of16"]]
            rr = read(path.with_suffix(".training.gz"))
            assert h["initial"] == rr["initial"] and rr["final"] == h["final"]
            aligned(receipts.setdefault(seed, rr), rr)
            for x, (r, order, y, v) in zip(
                rr["rows"], assignments(z, arm, seed, train), strict=True
            ):
                assert (
                    x["id"] == r["id"] and x["order"] == order and x["target"] == v == y
                )
            for k, mode in enumerate(z["rank_order"]):
                for l, (r, d) in enumerate(zip(test, z0["result"][mode], strict=True)):
                    y = d["output"]["y"]
                    assert (
                        d["id"] == r["id"]
                        and d["group"] == r["group"]
                        and grade(r, y) == d["passed"]
                    )
                    assert prompt("B", r, [k]) == d["prompt"]
                    points[i, j, k, l] = 100 * d["passed"]
                    fuzzy[i, j, k, l] = 100 * f1(r, y)
    ids, index = np.unique([x["group"] for x in test], return_inverse=True)
    tiers = np.array([tier(r, z["cuts"]) for r in test])
    g = np.eye(len(ids))[index]
    rng = np.random.default_rng(382021)
    n = 10000
    w = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=n)
    q = rng.multinomial(len(s), np.ones(len(s)) / len(s), size=n) / len(s)

    def boot(x, b=None):
        u = g if b is None else g * (tiers == b)[:, None]
        c = x @ u
        d = w @ u.sum(0)
        assert min(d) > 0
        y = np.einsum("ns...,ns->n...", np.moveaxis(c @ w.T, -1, 0), q)
        return y / d.reshape((n,) + (1,) * (y.ndim - 1))

    def ci(v, alpha=0.05):
        return np.quantile(v, [alpha / 2, 1 - alpha / 2], axis=0).tolist()

    def effect(x, family=1):
        return dict(
            estimate=x.mean(),
            fits=x.mean(-1).tolist(),
            joint=ci(boot(x), 0.05 / family),
            fits95=ci(q @ x.mean(-1)),
            articles95=ci((x.mean(0) @ g @ w.T) / (w @ g.sum(0))),
        )

    delta = points[0] - points[1]
    real = np.stack([delta[:, :, tiers == b].mean((0, 2)) for b in range(4)])
    sims = np.stack([boot(delta, b) for b in range(4)], 1)
    assert sims.shape == (n, 4, 2)
    methods = z["estimates"]
    baseline = len(methods) - 1
    mae = {}
    rank_error = {}
    for name, x in methods.items():
        p = np.array(x)
        mae[name] = np.abs(sims - p).mean((1, 2))
        rank_error[name] = np.abs((p[tiers]).mean(0) - delta.mean((0, 2))).tolist()

    def sign(x):
        return np.where(np.abs(x) < 1, 0, np.sign(x))

    result = dict(
        lock=commit,
        runs=runs,
        n=len(test),
        articles=len(ids),
        cells=real.tolist(),
        cell95=ci(sims),
        bin_counts=np.bincount(tiers).tolist(),
        primary=effect(delta[:, 0] - delta[:, 1]),
        native=effect(delta[:, 0]),
        alternate=effect(delta[:, 1]),
        predictions={},
        policies={},
    )
    for name, x in methods.items():
        p = np.array(x)
        result["predictions"][name] = dict(
            mae=float(abs(p - real).mean()),
            interval=ci(mae[name]),
            audit_minus_this=ci(mae["audit"] - mae[name], 0.05 / baseline),
            absolute_errors=abs(p - real).tolist(),
            rank_errors=rank_error[name],
            correct_signs=int((sign(p) == sign(real)).sum()),
            proportion_predicted=1,
        )
    for i, arm in enumerate(a):
        result["policies"][arm] = dict(
            accuracy=points[i].mean((0, 2)).tolist(),
            f1=fuzzy[i].mean((0, 2)).tolist(),
            seed_means=points[i].mean(-1).tolist(),
            audit_minus_arm=[
                effect(points[-1, :, k] - points[i, :, k], 4) for k in [0, 1]
            ],
        )
    baseline_scores = [v for k, v in result["predictions"].items() if k != "audit"]
    result["predictive_gate"] = bool(
        all(
            result["predictions"]["audit"]["mae"] <= 0.8 * x["mae"]
            and x["audit_minus_this"][1] < 0
            for x in baseline_scores
        )
    )
    (R / "B1.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["primary"], result["predictive_gate"])
    print({k: round(v["mae"], 3) for k, v in result["predictions"].items()})
    print({k: v["accuracy"] for k, v in result["policies"].items()})


if __name__ == "__main__":
    evaluate(sys.argv[1])
