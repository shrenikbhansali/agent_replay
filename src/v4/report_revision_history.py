"""Condition the archived public/SFT likelihood contrast on the historical split.
All score estimates apply to fixed fitted policies. CIs resample prompts.
"""

import numpy as np
from tiebench import load_json, save_json, sha256_file, hx
from . import NEW, REPORT
from . import uf_revision as v
from . import hidden_preference as h

DATA = "bdccd8d5c3dbea463506174e211d746e64fc586e65d9c5ea39a75f456c7ab45f"
DRAWS = 10000
NAMES = ("public", "released", "reversed", "soft", "random", "paired", "public_minus_released")
STATS = ("shift", "reward", "raw", "norm")


def metrics(scores, length):
    """All arrays are n by 2 sums in units of 10^-5 nats."""
    base = scores["zs_base", 0]

    def one(key):
        val = scores[key]
        z = h.features(val, base, length)
        return np.stack(
            [
                (z["sum_margin"] - ((base[:, 0] - base[:, 1]) / h.SCALE)),
                z["reward_win"],
                z["raw_win"],
                z["norm_win"],
            ],
            axis=1,
        )

    public = one(("zd_released", 0))

    def ensemble(a):
        return np.mean([one((a, s)) for s in h.SEEDS], axis=0)

    main, other = ensemble("released"), ensemble("reversed")
    return np.stack(
        [public, main, other, ensemble("tie_aware"), ensemble("random"), main - other, public - main],
        axis=1,
    )


def summary(x, draws=DRAWS, seed=145501):
    """One independent group per prompt in a panel. No pooling between panels."""
    assert x.ndim == 3 and x.shape[1:] == (len(NAMES), len(STATS))
    n = len(x)
    if not n:
        return dict(n=0), None
    rng = np.random.default_rng(seed)
    y = x.reshape(n, -1)
    sims = []
    for i in range(0, draws, 200):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(draws - i, 200))
        sims.append((w.astype(float) @ y) / n)
    sim = np.concatenate(sims).reshape(draws, *x.shape[1:])
    return dict(n=n, **pack(x.mean(0), sim)), sim


def pack(x, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        name: {
            t: dict(point=float(x[j, k]), ci95=[float(lo[j, k]), float(hi[j, k])])
            for k, t in enumerate(STATS)
        }
        for j, name in enumerate(NAMES)
    }


def analyze(rows, roles, group, metrics, clip, t, draws=DRAWS):
    n = len(rows)
    assert n == len(set(group)) == len(roles) == len(metrics) == len(clip)
    status = np.array([r["status"] for r in roles])
    first = np.array([r.get("first", 0) for r in roles])
    delta = np.array([r.get("delta", 9) for r in roles])
    train_tie = np.array([r.get("training_tie", False) for r in roles])
    old = status != "absent"
    current = np.array([r["score_c"] - r["score_r"] for r in rows]) if t == "strict" else np.zeros(n)
    sets = dict(
        all=np.ones(n, bool),
        seen=old,
        absent=~old,
        same=status == "same",
        reverse=status == "reverse",
        chosen=status == "chosen",
        rejected=status == "rejected",
        neither=status == "neither",
        ambiguous=np.isin(status, ["multiple", "identical"]),
        same_winner=first == 1,
        other_winner=old & (delta != 9) & (first != 1),
        old_tie=train_tie,
        old_strict=(~train_tie) & (delta != 9),
        positive=(delta > 0) & (delta != 9),
        negative=delta < 0,
    )
    for code in [-2, -1, 0, 1, 2]:
        sets["code" + str(code)] = delta == code
    for k in ("all", "seen", "absent", "same", "chosen", "same_winner", "negative", "reverse"):
        sets[k + "_unclipped"] = sets[k] & (~clip)
    if t == "strict":
        for name, mask in (("small", current < 1), ("one", current == 1), ("wide", current > 1)):
            sets[name] = mask
            for k in ("absent", "seen", "negative", "same"):
                sets[name + "_" + k] = sets[k] & mask
    out = {}
    boot = {}
    for j, (k, mask) in enumerate(sets.items()):
        rec, x = summary(metrics[mask], draws, 145532 + j)
        out[k] = rec
        if k in ["seen", "absent", "same", "chosen", "positive", "negative"]:
            boot[k] = x
    differences = {}
    for a, b in [("seen", "absent"), ("same", "chosen"), ("positive", "negative"), ("same", "absent")]:
        assert not (sets[a] & sets[b]).any()
        if boot[a] is not None and boot[b] is not None:
            p = metrics[sets[a]].mean(0) - metrics[sets[b]].mean(0)
            differences[a + "_minus_" + b] = pack(p, boot[a] - boot[b])
    return dict(counts=out, differences=differences)


def run():
    assert sha256_file(v.CARD) == DATA
    roles = v.read()
    _, archive, _ = h.archive()
    weights = load_json(v.PATH / "weights.json")
    assert weights["manifest"] == v.PIN
    assert all(z["match"] for z in weights["status"].values())
    links = load_json(REPORT / "hidden_preference.json")
    out = {}
    for t in ("ties", "strict", "related"):
        rows, _, g, _, signature = h.load_pairs(t)
        cache = np.load(NEW / "hidden" / (t + "_orientation.npz"), allow_pickle=False)
        assert signature == links["sources"][t]["raw"]
        length, clip = cache["lengths"], cache["clipped"]
        assert hx(length.tolist()) == links["sources"][t]["counts"]
        assert np.array_equal(cache["group"], g)
        values = metrics(h.load_scores(t, rows, archive, length), length)
        records = roles[t]
        assert records["oct24"] == records["oct27"]
        rec = analyze(rows, records["oct24"], g, values, clip, t)
        for k in ("all", "seen", "absent", "same", "chosen", "negative", "reverse"):
            x = rec["counts"][k]
            if not x["n"]:
                print(t, k, 0, flush=True)
                continue
            display = [
                round(x[m][l]["point"], 2)
                for m, l in [
                    ("public", "shift"),
                    ("public", "reward"),
                    ("released", "reward"),
                    ("paired", "reward"),
                ]
            ]
            print(t, k, x["n"], display, flush=True)
        out[t] = rec
    dest = v.PATH / "policy.json"
    result = dict(
        prior=v.PRE,
        legacy=DATA,
        weights=sha256_file(v.PATH / "weights.json"),
        score=h.E15,
        analysis=sha256_file(__file__),
        panels=out,
        draws=DRAWS,
    )
    if dest.exists():
        assert load_json(dest) == result
    else:
        print(save_json(dest, result))


if __name__ == "__main__":
    run()
