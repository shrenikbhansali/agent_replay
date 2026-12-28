"""PPE panels for new reward models with fixed candidate and occurrence alignment."""
from itertools import combinations

import numpy as np

import match
import ppe
import transfer


def literal(y, original, values):
    """A second calculation with comparisons indexed explicitly by correct answer."""
    passes = np.zeros(values.shape[-1], dtype=int)
    ties = passes.copy()
    each = []
    for labels, pairs, scores in zip(y, original, values, strict=True):
        n = int(labels.sum())
        assert 0 < n < len(labels)
        grid = scores[labels, None, :] - scores[~labels][None, :, :]
        each.append(((grid > 0) + 0.5*(grid == 0)).mean((0, 1)))
        for i, j in pairs:
            assert labels[i] != labels[j]
            passes += (scores[i] > scores[j]) == labels[i]
            ties += scores[i] == scores[j]
    return passes, ties, np.asarray(each)


def pack(x, scores, task, rng):
    """The 13 archived predictors and length are the only covariates."""
    assert x["scores"].shape == scores.shape[:2] + (14,)
    assert np.isfinite(scores).all() and scores.shape[:2] == x["y"].shape
    d = match.support(x["y"], x["original"])
    old = match.alternatives(x["scores"], x["length"], d)
    current = match.alternatives(scores, x["length"], d)
    wide = match.alternatives(scores, x["length"], d, wide=True)
    for key in ("n", "rows", "starts", "idx"):
        assert np.array_equal(old[key], current[key])
    win, tie, auc = literal(x["y"], x["original"], scores)
    assert np.array_equal(win, current["released"].sum(0))
    np.testing.assert_allclose(auc, match.auc(x["y"], scores))
    rows = old["rows"]
    order = np.concatenate([rng.permutation(q) + i for q, i in zip(old["n"], old["starts"], strict=True)])
    assert np.array_equal(rows, rows[order])
    X = old["count"] - old["mean"][rows]
    y = current["count"] - current["mean"][rows]
    weights = 1/(old["n"][rows]*len(old["n"]))
    left = X.T*weights
    half = np.add.reduceat(current["half"], current["starts"], axis=0) / current["n"][:, None] / 2
    methods = dict(released=current["released"], uniform=current["mean"], within_side=wide["mean"],
                   shorter_gap=current["nearest"], longer_gap=current["farthest"],
                   half=current["half_original"]/2, half_uniform=half, cross32=auc*5,
                   top32=match.utility(x["y"], scores)*5)
    return dict(
        task=task, n=len(x["y"]), wins=win.tolist(), ties=tie.tolist(), methods=methods,
        candidate=current, wide=wide, cov=left@X, cross=left@y, control=left@y[order],
        X=X, y=y, w=weights,
    )


def coefficients(train):
    """Fit one model per target, subtracting coefficients is the same as fitting differences."""
    assert len(train) == 4 and len({s["task"] for s in train}) == 4
    X = np.concatenate([s["X"]*np.sqrt(s["w"][:, None]/4) for s in train])
    y = np.concatenate([s["y"]*np.sqrt(s["w"][:, None]/4) for s in train])
    lam = transfer.PENALTY
    g = np.mean([s["cov"] for s in train], 0) + lam*np.eye(14)
    regression, control = [np.linalg.solve(g, np.mean([s[k] for s in train], 0))
                           for k in ("cross", "control")]
    weights = np.linalg.lstsq(np.vstack([X, np.sqrt(lam)*np.eye(14)]),
                              np.vstack([y, np.zeros((14, y.shape[1]))]), rcond=None)[0]
    np.testing.assert_allclose(weights, regression, atol=1.0e-11, rtol=0.0)
    return regression, control


def predict(X, layout, coeff, pairs):
    """No target output is accepted by this function."""
    assert set(layout) == {"starts", "rows"}
    obj = np.stack([X @ (coeff[:, i] - coeff[:, j]) for i, j in pairs], axis=1)
    return [transfer.choose(layout, np.round(obj, 12), op) for op in (np.minimum, np.maximum)]


def fixed(x, pairs):
    sets = {}
    for key in ("candidate", "wide"):
        s = x[key]
        delta = np.stack([s["count"][:, i] - s["count"][:, j] for i, j in pairs], axis=1)
        sets[key] = [transfer.choose(s, delta, op) for op in (np.minimum, np.maximum)]
    return sets


def test_panel(p, train, names):
    assert p["task"] not in {t["task"] for t in train}
    pairs = list(combinations(range(len(names)), 2))
    layout = {k: p["candidate"][k] for k in ("starts", "rows")}
    coef, shuffled = coefficients(train)
    methods = dict(
        predicted=predict(p["X"], layout, coef, pairs),
        placebo=predict(p["X"], layout, shuffled, pairs),
        **fixed(p, pairs),
    )
    mean = {k: (value.mean(0)/5).tolist() for k, value in p["methods"].items()}
    evaluated = {}
    for h, (i, j) in enumerate(pairs):
        record = {}
        for rule, choices in methods.items():
            s = p["wide" if rule == "wide" else "candidate"]
            v = np.asarray([s["count"][k[:, h]][:, [i, j]].mean(0)/5 for k in choices])
            record[rule] = v.tolist()
        evaluated[names[i]+"_"+names[j]] = record
    return dict(n=p["n"], wins=p["wins"], ties=p["ties"], accuracy=mean,
                comparison=evaluated, names=list(names))


def collapse(tables):
    assert len(tables) == 5
    t = next(iter(tables.values()))
    assert all(s["names"] == t["names"] for s in tables.values())
    return dict(
        accuracy={k: np.mean([x["accuracy"][k] for x in tables.values()], 0).tolist()
                  for k in t["accuracy"]},
        comparison={
            pair: {k: np.mean([x["comparison"][pair][k] for x in tables.values()], 0).tolist()
                   for k in methods} for pair, methods in t["comparison"].items()},
        names=t["names"],
    )


def describe(table):
    out = {}
    for pair, record in table["comparison"].items():
        i, j = [table["names"].index(k) for k in pair.split("_")]
        gap = {k: x[i] - x[j] for k, x in table["accuracy"].items()}
        spans = {k: [float(x-y) for x, y in values] for k, values in record.items()}
        checks = {}
        for k in ("candidate", "wide"):
            low, high = spans[k]
            assert low-1e-12 <= gap["released"] <= high+1e-12
            for r in ("predicted", "placebo"):
                assert low-1e-12 <= min(spans[r]) and max(spans[r]) <= high+1e-12
            checks[k] = low < -1.0e-12 and high > 1.0e-12
        for r in ("predicted", "placebo"):
            checks[r] = min(spans[r]) < -1.0e-12 and max(spans[r]) > 1.0e-12
        out[pair] = dict(gaps=gap, limits=spans, reversals=checks,
                         shift={k: b-a for k, (a, b) in spans.items()})
    table["results"] = out
    return table


def study(root, scores, names):
    seed = np.random.default_rng(transfer.CONTROL_SEED)
    data = {}
    for task in ppe.TASKS:
        x, meta = ppe.load(root, task)
        assert len(meta["models"]) == 14 and meta["models"][-1] == ppe.CONTROL
        assert scores[task].shape == (len(x["y"]), 32, len(names))
        data[task] = pack(x, scores[task], task, seed)
    tables = {t: test_panel(v, [s for k, s in data.items() if k != t], names)
              for t, v in data.items()}
    tables["macro"] = collapse(tables)
    return {k: describe(r) for k, r in tables.items()}
