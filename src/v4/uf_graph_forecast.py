"""Freeze unscaled and once-calibrated graph forecasts, before the new evaluations."""

import numpy as np
from tiebench import credit_graph as cg, load_json, save_json, sha256_file
from . import REPORT
from . import uf_graph as graph
from . import hidden_preference as h
from . import uf_join as join
from . import reference_curve as rc

INPUT = "9817af5aabedf67fe2edff6be61e6549a9058c2205a08111c059161a28723f9f"
RANK = REPORT / "hidden/source_rank.json"
LOCK = REPORT / "hidden/graph_forecast.json"


def historical(t, roster):
    """Per seed by case. Signs are with respect to the stored order."""
    _, history, _ = h.archive()
    full = join.read()[t]
    groups, _, _, _, _, scores = rc.read(t, full, history)
    lookup = [z for z in full if z["unique"]] if t == "strict" else full
    assert len(lookup) == len(groups)
    keep = np.array([z["unique"] and all(g in roster for g in z["models"]) for z in lookup])
    ids = np.array(
        [[roster.index(g) for g in z["models"]] for z, k in zip(lookup, keep, strict=True) if k]
    )

    def model(a):
        return np.stack([scores[a, s][keep] for s in h.SEEDS])

    diff = model("released") - model("reversed")
    y = h.BETA * (diff[:, :, 0] - diff[:, :, 1]) / h.SCALE
    return ids, y, groups[keep]


def nonnegative(y, pred):
    den = np.sum(pred * pred)
    if den <= 0:
        return 0.0
    return max(0.0, float(np.sum(y * pred) / den))


def inference(base, roster, core):
    loc = [roster.index(g) for g in core["roster"]]
    c = np.array([v for k, v in base.items() if k.startswith("archive")], float).mean(0)
    strict, ties = c[:, loc, :][:, :, loc]
    u = core["comparisons"]
    x = h.BETA * np.array(u["released"]["score"])
    y = h.BETA * np.array(u["reversed"]["score"])
    np.testing.assert_allclose(x - y, h.BETA * np.array(core["main"]["score"]), atol=1e-8)
    a = strict + ties
    a = a + a.T
    pos = cg.estimate(strict + ties)
    neg = cg.estimate(strict + ties.T)
    v = (ties - ties.T).sum(1)
    t = (ties + ties.T).sum(1)
    np.testing.assert_allclose(cg.reconstruct(a, pos, neg), v, atol=1e-7)
    calc = cg.reconstruct(a, x, y)

    def stats(z):
        g, k = np.triu_indices(len(x), 1)
        true = v / t
        sign = np.sign((z[g] - z[k]) * (true[g] - true[k]))
        return dict(order=float(np.sum(0.5 + 0.5 * sign)), r=float(np.corrcoef(z, true)[0, 1]))

    return dict(
        roster=core["roster"],
        counts=t.tolist(),
        actual=v.tolist(),
        estimated=calc.tolist(),
        tenable=(np.abs(calc) <= t + 1e-10).tolist(),
        over=int(np.count_nonzero(np.abs(calc) > t + 1e-10)),
        absolute=float(np.mean(np.abs(calc - v))),
        weighted=float(np.sum(np.abs(calc - v)) / np.sum(t)),
        reverse=stats(calc / t),
        direct=stats(x - y),
        graph=stats(pos - neg),
        oracle=stats(v / t),
    )


def frozen():
    assert sha256_file(graph.CARD) == INPUT
    rec = graph.read()
    out = {}
    for k, v in rec["graphs"].items():
        out[k] = cg.forecast(*v)
    roster = rec["roster"]
    keys = list(out["natural_0"])
    z = {
        key: np.mean([x[key] for k, x in out.items() if k.startswith("archive")], axis=0)
        for key in keys
    }
    out["archive"] = z
    core = load_json(RANK)["results"]["core"]
    archive = historical("strict", core["roster"])
    ids, y, _ = archive
    assert len(ids) == 1683
    pos = np.array([roster.index(g) for g in core["roster"]])
    ix = pos[ids]
    slopes = {}
    for key, w in z.items():
        pred = w[ix[:, 0]] - w[ix[:, 1]]
        slopes[key] = nonnegative(y.mean(axis=0), pred)
    ref = {g: float(h.BETA * v) for g, v in zip(core["roster"], core["main"]["score"], strict=True)}
    inv = inference(rec["graphs"], roster, core)
    return dict(
        plan=graph.PLAN,
        source=sha256_file(__file__),
        rank=sha256_file(RANK),
        forecast=sha256_file(cg.__file__),
        graph=INPUT,
        roster=roster,
        beta=h.BETA,
        slopes=slopes,
        constants=ref,
        inverse=inv,
        vectors={k: {n: v.tolist() for n, v in bank.items()} for k, bank in out.items()},
    )


def read():
    graph.check()
    data = load_json(LOCK)
    assert data["source"] == sha256_file(__file__)
    assert data["graph"] == sha256_file(graph.CARD) == INPUT
    assert data["rank"] == sha256_file(RANK) and data["forecast"] == sha256_file(cg.__file__)
    assert data["plan"] == graph.PLAN and data["beta"] == h.BETA
    return data


def predictions(bank, roster):
    info = read()
    ix = [info["roster"].index(g) for g in roster]
    unscaled = {k: np.asarray(v)[ix] for k, v in info["vectors"][bank].items()}
    result = {
        **unscaled,
        **{"cal_" + k: info["slopes"][k] * z for k, z in unscaled.items() if k != "zero"},
    }
    if not bank.startswith("bridge") and all(g in info["constants"] for g in roster):
        result["prior_policy"] = np.array([info["constants"][g] for g in roster])
    return result


def run():
    out = frozen()
    if LOCK.exists():
        assert read() == out
    else:
        print("forecast", save_json(LOCK, out))
    print("scales", out["slopes"])
    print("inverse", {k: v for k, v in out["inverse"].items() if type(v) != list})


if __name__ == "__main__":
    run()
