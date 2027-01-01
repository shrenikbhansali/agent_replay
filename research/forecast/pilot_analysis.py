"""Development-only replay. Recompute all outcomes, paired units, exposure and variance separately."""

from common import D, R, grade, normalize, read, get, sha
from pathlib import Path
import json, numpy as np, sys, os
from student import view, schedule


def aligned(a, b):
    assert a["initial"] == b["initial"] and [r["units"] for r in a["steps"]] == [
        r["units"] for r in b["steps"]
    ]
    for x, y in zip(a["rows"], b["rows"], strict=True):
        assert [x[k] for k in ["id", "target", "loss_units"]] == [
            y[k] for k in ["id", "target", "loss_units"]
        ]


def supported(r, j):
    s = " " + normalize(r["c"][j]) + " "
    return int(any(" " + normalize(x) + " " in s for x in r["gold"] if normalize(x)))


def summary(e, groups):
    means = e.mean(1)
    w = "paired differences, seed by cluster"
    ids, ix = np.unique(groups, return_inverse=True)
    g = np.eye(len(ids))[ix]
    z = e @ g
    n = g.sum(0)
    rng = np.random.default_rng(381025)
    sims = 5000
    u = rng.multinomial(len(n), np.ones(len(n)) / len(n), size=sims)
    a = rng.multinomial(len(e), np.ones(len(e)) / len(e), size=sims) / len(e)
    q = (u @ z.T) / (u @ n)[:, None]
    return dict(
        mean=means.mean(),
        by_seed=means.tolist(),
        description=w,
        cluster_se=float(q.mean(1).std()),
        seed_sd=float(means.std(ddof=1)),
        joint95=np.quantile((q * a).sum(1), [0.025, 0.975]).tolist(),
        clusters=len(n),
    )


def analyze(w, jobs):
    wB = w == "B"
    tr = read(D / f"collect_{w}_{8175119 if wB else 8175118}.gz")
    logs = tr["logs"]
    pop = get(w, "pilot")[: 384 if wB else 256]
    E = {}
    out = {}
    loaded = {}
    seen = set()
    ekeys = ("native", "alternate", "none") if wB else ("native", "early", "late")
    for id in jobs:
        (path,) = D.glob(f"pilot_{w}_*_{id}.gz")
        z = read(path)
        meta = z["info"]
        arm = meta["arm"]
        s = meta["seed"]
        assert (arm, s) not in seen
        seen.add((arm, s))
        rates = {}
        if arm != "base":
            receipt = read(path.with_suffix(".training.gz"))
            loaded[arm, s] = receipt
            for line, (r, a, y, target) in zip(
                receipt["rows"],
                schedule(w, tr, arm, s, 512 if wB else 256),
                strict=True,
            ):
                assert (
                    line["id"] == r["id"]
                    and line["order"] == a
                    and line["label"] == y
                    and line["target"] == target
                )
        for k in ekeys:
            vals = []
            for x, r in zip(z["result"]["pilot_" + k], pop, strict=True):
                a = view(w, r, k)
                y = x["output"]["y"]
                p = int(grade(r, y) if wB else a[y] in r["pass_ids"])
                assert x["id"] == r["id"] and a == x["order"] and x["passed"] == p
                vals.append(p)
            E[arm, s, k] = np.array(vals) * 100.0
            rates[k] = np.mean(E[arm, s, k])
        out[id] = dict(
            arm=arm,
            seed=s,
            rates=rates,
            repeat_changed_of16=meta["changed"],
            gpu_seconds=meta["wall_s"],
            hash=sha(path.read_bytes()),
        )
    seeds = sorted(k[1] for k in loaded if k[0] == "keep")
    for s in seeds:
        aligned(loaded["keep", s], loaded["redraw", s])
    stats = {}
    for k in ekeys:
        stats[k] = np.stack([E["keep", s, k] - E["redraw", s, k] for s in seeds])
    pos, neg = ekeys[:2] if wB else ekeys[1:]
    stats["difference"] = stats[pos] - stats[neg]
    results = {k: summary(v, [r["group"] for r in pop]) for k, v in stats.items()}
    if wB:
        exposure = lambda d: supported(d["data"], d["order"][0])
        flags = [d["order"][0] == 0 for d in logs]
    else:
        exposure = lambda d: int(d["order"][0] in d["data"]["pass_ids"])
        flags = [exposure(d) for d in logs]
    assoc = {}
    for k, f in [("present", exposure), ("first", lambda d: int(d["order"][0] == 0))]:
        assoc[k] = dict(
            pool=np.mean([f(d) for d in logs]),
            accepted=np.mean([f(d) for d in logs if d["keep"]]),
        )
    valid = [d for d in logs if d["keep"]]
    assoc["observed_acceptance"] = len(valid) / len(logs)
    if not wB:
        assoc["top_chosen_given_acceptance"] = np.mean(
            [d["output"]["y"] == 0 for d in valid]
        )
        assoc["uniform"] = np.mean([1 / len(d["data"]["c"]) for d in valid])
    else:
        assoc["accepted_support_advantage"] = np.mean(
            [
                exposure(d) - np.mean([supported(d["data"], j) for j in (0, 1)])
                for d in valid[:512]
            ]
        )
        assoc["pilot_support"] = [
            np.mean([supported(r, i) for r in pop]) for i in (0, 1)
        ]
    result = dict(
        w=w,
        jobs=out,
        estimates=results,
        exposure=assoc,
        teacher=dict(
            requested=len(logs),
            accepted=len(valid),
            repeat_changed_of16=tr["config"]["repeat"],
        ),
    )
    (R / (w + "_development.json")).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(assoc)
    for k, v in results.items():
        print(
            k,
            round(v["mean"], 2),
            np.round(v["joint95"], 2),
            round(v["seed_sd"], 2),
            round(v["cluster_se"], 2),
        )


if __name__ == "__main__":
    analyze(sys.argv[1], sys.argv[2:])
