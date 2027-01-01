"""One-way B1 lock. Reads only collection, pilot, calibration and the frame manifest."""

from common import *
from pilot_analysis import supported, analyze
from student import schedule
import numpy as np, datetime

H = Path(__file__).resolve().parent


def tier(r, cuts):
    return int(
        np.searchsorted(
            cuts, (r["scores"][0] - r["scores"][1]) / max(r["scores"][0], 1e-9)
        )
    )


def projected(rows, k):
    return np.mean([x["passed"] for x in rows[k]])


def freeze():
    lock = H / "protocols/B1.json"
    assert not lock.exists()
    ids = [8175398, 8175399, 8175401, 8175402, 8175403]
    analyze("B", [str(i) for i in ids])
    c = get("B", "cal")
    p = get("B", "pilot")[:384]
    coll = read(D / "collect_B_8175119.gz")
    cuts = np.quantile(
        [(r["scores"][0] - r["scores"][1]) / max(r["scores"][0], 1e-9) for r in c],
        [0.25, 0.5, 0.75],
    )
    support = np.array(
        [
            [
                np.mean([supported(r, j) for r in c if tier(r, cuts) == i])
                for j in [0, 1]
            ]
            for i in range(4)
        ]
    )
    ps = np.array([[supported(r, j) for j in [0, 1]] for r in p]).mean(0)
    q = {}
    files = []
    for job in ids:
        (fn,) = D.glob("pilot_B_*_" + str(job) + ".gz")
        files.append(fn)
        z = read(fn)
        assert z["info"]["decoding"] == "greedy-v2"
        q[job] = z["result"]
    keylist = ["native", "alternate"]
    M = np.array(
        [
            [[x["passed"] for x in q[job]["pilot_" + k]] for k in keylist]
            for job in ids[1:]
        ]
    )
    diff = (M[:2] - M[2:]).mean(0) * 100
    binned = np.array(
        [diff[:, [tier(r, cuts) == i for r in p]].mean(1) for i in range(4)]
    )
    rank = diff.mean(1)
    b = (rank[0] - rank[1]) / (ps[0] - ps[1])
    a = rank[0] - b * ps[0]
    fn = D / "calibration_B_8175404.gz"
    files.append(fn)
    o = read(fn)["z"]
    frozen = [
        [projected(d, k + name) for name in keylist]
        for d, k in [(o, ""), (q[ids[0]], "cal_")]
    ]
    og, qg = [x - y for x, y in frozen]
    gain = float(np.clip(og / qg, 0.5, 1.5)) if qg >= 0.05 else 1.0

    def shift(seeds):
        dif = []
        for s in seeds:
            u = []
            for arm in ["keep", "redraw"]:
                u.append(
                    [
                        [supported(r, order[0]), int(order == [0])]
                        for r, order, label, y in schedule("B", coll, arm, s, 512)
                    ]
                )
            dif.append(np.subtract(*u))
        return np.mean(dif, axis=(0, 1))

    seeds = list(range(382001, 382006))
    ds, dm = shift(seeds)
    old = shift([381001, 381002])[0]
    raw = (a + b * support) * ds / old
    forecast = raw * gain
    zero = np.zeros_like(forecast)
    methods = dict(
        audit=forecast,
        no_effect=zero,
        invisible_bit=zero,
        rank_marginal=zero + np.array([1.0, -1.0]) * dm * 50,
        association=ds * 100 * (support - 0.5),
        unscaled=raw,
        inherited=zero + np.array([1.0, -1.0]) * og * 50,
        by_rank=zero + rank,
        by_cell=binned,
    )
    design = dict(
        created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        development_jobs=ids,
        protocol="B1",
        learner="o37",
        seeds=seeds,
        arms=["keep", "redraw", "remove", "gate", "audit"],
        q_seeds=[381001, 381002],
        n=1536,
        ntrain=512,
        rank_order=keylist,
        cuts=cuts.tolist(),
        support=support.tolist(),
        calibrated=frozen,
        calibration_gain=gain,
        training_delta=ds,
        training_rank_delta=dm,
        development_delta=old,
        slope=b,
        intercept=a,
        gate=(support >= 0.5).tolist(),
        audit=(forecast > 1).tolist(),
        estimates={k: x.tolist() for k, x in methods.items()},
    )
    design["hashes"] = kv(
        files
        + [
            D / "collect_B_8175119.gz",
            R / "B_frame.json",
            R / "B_development.json",
            *[
                Path("research/forecast") / p
                for p in [
                    "protocols/B1.md",
                    "common.py",
                    "student.py",
                    "pilot_analysis.py",
                    "confirm.py",
                    "lock.py",
                    "evaluate.py",
                    "calibrate.py",
                    "replay.py",
                ]
            ],
        ]
    )
    with lock.open("x") as f:
        json.dump(design, f, sort_keys=True, indent=2)
        f.write("\n")
    print(
        "audit, gate, forecast, calibration gain",
        design["audit"],
        design["gate"],
        forecast,
        gain,
    )


if __name__ == "__main__":
    freeze()
