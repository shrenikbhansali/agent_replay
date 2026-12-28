"""Opponent choices on PPE using other models or out-of-task training only."""

import argparse
import json
from pathlib import Path

import numpy as np

import bounds
import match
import ppe
import run

PENALTY = 0.01
CONTROL_SEED = 37149
PROXIES = np.array([0, 3, 6, 9, 12])
TEST = np.setdiff1d(np.arange(13), PROXIES)
I, J = np.triu_indices(13, 1)
M = 14
POLICIES = ("hard", "easy", "toward_b", "toward_a", "placebo_b", "placebo_a")


def panel(root, t, rng, names):
    x, meta = ppe.load(root, t)
    assert names == meta["models"]
    d = match.support(x["y"], x["original"])
    s = match.alternatives(x["scores"], x["length"], d)
    k = s["rows"]
    # Re-score all eligible tests from the ordered pairs on the public index.
    c = d["correct"][k]
    left = d["left"][k]
    w = s["idx"]
    u = np.where(left, c, w)
    v = np.where(left, w, c)
    truth = x["y"][k[:, None], u]
    choice = x["scores"][k[:, None], u] > x["scores"][k[:, None], v]
    assert np.array_equal((choice == truth[:, :, None]).sum(1), s["count"])
    z = s["count"] - s["mean"][k]
    weight = 1.0 / (len(s["n"]) * s["n"][k])
    shuffled = np.concatenate(
        [rng.permutation(n) + a for a, n in zip(s["starts"], s["n"], strict=True)]
    )
    assert np.array_equal(k, k[shuffled])
    left = z.T * weight
    cw = left @ z
    sw = left @ z[shuffled]
    return dict(task=t, s=s, z=z, weight=weight, cw=cw, sw=sw)


def fit(cov, target, i, j):
    proxy = np.setdiff1d(np.arange(M), [i, j])
    A = cov[np.ix_(proxy, proxy)] + PENALTY * np.eye(len(proxy))
    b = target[proxy, i] - target[proxy, j]
    beta = np.zeros(M)
    beta[proxy] = np.linalg.solve(A, b)
    return beta


def coefficients(train):
    g = np.mean([s["cw"] for s in train], axis=0)
    h = np.mean([s["sw"] for s in train], axis=0)
    result = []
    for matrix in (g, h):
        coef = np.array([fit(g, matrix, i, j) for i, j in zip(I, J, strict=True)]).T
        reverse = np.array([fit(g, matrix, j, i) for i, j in zip(I, J, strict=True)]).T
        assert np.array_equal(coef, -reverse)
        result.append(coef)
    ordinary = np.ones_like(result[0])
    ordinary[-1, :] = 0.0
    ordinary[I, np.arange(len(I))] = ordinary[J, np.arange(len(J))] = 0.0
    for x in [ordinary] + result:
        assert (x[I, np.arange(len(I))] == 0).all() and (
            x[J, np.arange(len(J))] == 0
        ).all()
    return ordinary, *result


def direct_fit(train, i, j):
    proxy = np.setdiff1d(np.arange(M), [i, j])
    a = np.concatenate(
        [f["z"] * np.sqrt(f["weight"][:, None] / len(train)) for f in train]
    )
    design = np.vstack([a[:, proxy], np.sqrt(PENALTY) * np.eye(len(proxy))])
    b = np.r_[a[:, i] - a[:, j], np.zeros(len(proxy))]
    return np.linalg.lstsq(design, b, rcond=None)[0]


def choose(s, values, op):
    # Always take the first legal optimum. Rows of counts are in lexicographic order.
    best = op.reduceat(values, s["starts"], axis=0)
    ids = np.arange(len(values))[:, None]
    take = np.minimum.reduceat(
        np.where(values == best[s["rows"]], ids, len(ids)), s["starts"], axis=0
    )
    assert (s["rows"][take] == np.arange(len(best))[:, None]).all()
    return take


def common_index(s, score):
    val = score[:, PROXIES].sum(1)
    return [bounds.first_best(val, s, op) for op in (np.minimum, np.maximum)]


def decisions(s, design, coeff):
    value = np.round(design @ coeff, 12)
    # Independent check with ineligible entries of the design masked to constants.
    # The 13 inputs plus control can be correlated. The two targeted columns can
    # only enter on the training tasks.
    for h, (i, j) in enumerate(zip(I, J, strict=True)):
        col = np.setdiff1d(np.arange(M), [i, j])
        assert coeff[i, h] == coeff[j, h] == 0.0
        masked = design.copy()
        masked[:, [i, j]] = -10
        np.testing.assert_allclose(
            masked @ coeff[:, h], value[:, h], rtol=0.0, atol=5.1e-13
        )
        assert len(col) == M - 2
    return [choose(s, value, op) for op in (np.minimum, np.maximum)]


def apply_one(p, train, check):
    s = p["s"]
    X = s["count"]
    K = common_index(s, X)
    mask = X.copy()
    mask[:, TEST] = 327
    assert np.array_equal(K, common_index(s, mask))
    overall = dict(
        hard=X[K[0]].mean(0) * 20.0,
        easy=X[K[1]].mean(0) * 20.0,
        uniform=s["mean"].mean(0) * 20.0,
        released=s["released"].mean(0) * 20.0,
    )
    coefs = coefficients(train)
    for a, b in check:
        h = np.flatnonzero((I == min(a, b)) & (J == max(a, b)))[0]
        col = np.setdiff1d(np.arange(M), [a, b])
        direct = direct_fit(train, int(I[h]), int(J[h]))
        np.testing.assert_allclose(coefs[1][col, h], direct, rtol=1.0e-10, atol=1.0e-12)
    known = [
        decisions(s, X, coefs[0]),
        decisions(s, p["z"], coefs[1]),
        decisions(s, p["z"], coefs[2]),
    ]
    # Held-out output of both models on the same chosen assignments.
    selected = {
        rule: np.array([X[take, I].mean(0), X[take, J].mean(0)]) * 20.0
        for rule, take in zip(
            POLICIES, [v for sets in known for v in sets], strict=True
        )
    }
    return overall, selected


def common(table):
    orders = {k: TEST[run.rank(a[TEST])].tolist() for k, a in table.items()}
    a, b = orders["released"][:2]
    return dict(
        test=TEST.tolist(),
        orders=orders,
        scores={k: v[TEST].tolist() for k, v in table.items()},
        changes={
            f"{x}_{y}": run.pair_changes(table[x][TEST], table[y][TEST])
            for x, y in [
                ("hard", "easy"),
                ("released", "hard"),
                ("released", "easy"),
                ("released", "uniform"),
            ]
        },
        leader=a,
        runner=b,
        gaps={k: float(v[a] - v[b]) for k, v in table.items()},
    )


def stats(delta, ref, width):
    hard, easy = delta
    effect = easy - hard
    signs = lambda x: np.sign(np.round(x, 10))
    frac = effect[width > 1.0e-10] / width[width > 1.0e-10]
    return dict(
        median=float(np.median(effect)),
        mean=float(np.mean(effect)),
        minimum=float(effect.min()),
        maximum=float(effect.max()),
        positive=int((signs(effect) > 0).sum()),
        zero=int((signs(effect) == 0).sum()),
        negative=int((signs(effect) < 0).sum()),
        median_fraction=float(np.median(frac)),
        reversal=int((signs(hard) * signs(easy) < 0).sum()),
        reversal_strict=int(
            ((signs(hard) * signs(easy) < 0) & (signs(ref) != 0)).sum()
        ),
        to_first=int((signs(ref) * signs(hard) < 0).sum()),
        to_second=int((signs(ref) * signs(easy) < 0).sum()),
    )


def summarize(ref, table, pair):
    old = np.array(ref["values"]["released"])
    np.testing.assert_allclose(old, table["released"])
    records = {(min(z["a"], z["b"]), max(z["a"], z["b"])): z for z in ref["pairs"]}
    base = old[I] - old[J]
    gap = {k: v[0] - v[1] for k, v in pair.items()}
    width = np.array([records[i, j]["hi"] - records[i, j]["lo"] for i, j in zip(I, J)])
    rows = []
    for h, (i, j) in enumerate(zip(I, J, strict=True)):
        src = records[i, j]
        a, b = src["a"], src["b"]
        sign = 1 if i == a else -1
        assert abs(src["released"] - base[h] * sign) < 1.0e-10

        def acc(r):
            g = gap[r][h] * sign
            assert src["lo"] - 1.0e-10 <= g <= src["hi"] + 1.0e-10
            return float(g)

        policy = {k: acc(k) for k in POLICIES}
        if sign < 0:
            for x, y in (("toward_a", "toward_b"), ("placebo_a", "placebo_b")):
                policy[x], policy[y] = policy[y], policy[x]
        rows.append(dict(a=a, b=b, original=src["released"], **policy))
    by = {
        tag: stats((gap[p], gap[q]), base, width)
        for tag, p, q in [
            ("difficulty", "hard", "easy"),
            ("learned", "toward_b", "toward_a"),
            ("permutation", "placebo_b", "placebo_a"),
        ]
    }
    ordered = {(z["a"], z["b"]): z for z in rows}
    return dict(
        common=common(table),
        summary=by,
        pairs=[ordered[v["a"], v["b"]] for v in ref["pairs"]],
    )


def compute(root, ref):
    rng = np.random.default_rng(CONTROL_SEED)
    panels = [panel(root, t, rng, ref["models"]) for t in ppe.TASKS]

    def lead(key):
        return tuple(ref["panels"][key][item] for item in ("leader", "runner"))

    raw = []
    out = {}
    for p in panels:
        key = p["task"]
        train = [x for x in panels if x["task"] != key]
        z = apply_one(p, train, {lead(key), lead("macro")})
        raw.append(z)
        out[key] = summarize(ref["panels"][key], *z)
    full = [
        {k: np.mean([z[i][k] for z in raw], axis=0) for k in raw[0][i]}
        for i in range(2)
    ]
    out["macro"] = summarize(ref["panels"]["macro"], *full)
    return dict(
        penalty=PENALTY,
        seed=CONTROL_SEED,
        models=ref["models"],
        proxies=PROXIES.tolist(),
        panels=out,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache", type=Path)
    arg.add_argument("report", type=Path)
    grp = arg.add_mutually_exclusive_group()
    grp.add_argument("--output", type=Path)
    grp.add_argument("--check", type=Path)
    cfg = arg.parse_args()
    assert __debug__
    output = compute(cfg.cache, json.loads(cfg.report.read_bytes()))
    output["reference"] = ppe.digest(cfg.report)
    for t, v in output["panels"].items():
        s = v["summary"]["learned"]
        print(
            t,
            v["common"]["changes"]["hard_easy"]["strict"],
            "common reversals",
            s["reversal"],
            "learned",
            s["positive"],
            "positive",
            round(s["median"], 3),
            "pp median",
            round(v["summary"]["permutation"]["median"], 3),
            "shuffled",
        )
    if cfg.output:
        cfg.output.write_text(run.serialize(output))
    if cfg.check:
        run.check_result(output, cfg.check)
