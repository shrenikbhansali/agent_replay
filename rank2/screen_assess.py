"""Held-out cESA utility on intact displays. Conditional linked multiplier intervals."""
import json
import os
from pathlib import Path

import numpy as np

from rank2 import screen_fit as f, screen_panel as reader
from rank2.decision import save

DRAWS = 16384
SEED = 2026123202


def summarize(values, point, labels):
    count = len(values)
    i = int(.025*(count+1))-1
    j = count-1-i
    assert i >= 0 and np.isfinite(values).all() and np.isfinite(point).all()
    lo, hi = np.partition(values, [i, j], axis=0)[[i, j]]
    return {k: dict(point=float(100*x), lower=float(100*l), upper=float(100*h))
            for k, x, l, h in zip(labels, point, lo, hi, strict=True)}


def linked(data, rows, draws=DRAWS, mode="group", uniform=False):
    """Input indexed by language, then by label. Normalize within language."""
    assert mode in ("group", "both", "rater")
    keys = sorted(data)
    rng = np.random.default_rng(SEED+("group", "both", "rater").index(mode))
    def bank(name):
        ids = sorted(set().union(*(set(getattr(data[k], name)) for k in keys)))
        return {v: i for i, v in enumerate(ids)}, rng.exponential(size=(draws, len(ids)))
    group, eg = bank("group") if mode != "rater" else (None, None)
    rater, er = bank("rater") if mode != "group" else (None, None)
    names = sorted(rows[keys[0]])
    base = np.zeros(len(names))
    values = np.zeros((draws, len(names)))
    for key in keys:
        p = data[key]
        x = np.column_stack([rows[key][n] for n in names])
        assert sorted(rows[key]) == names and x.shape == (p.n, len(names))
        w = np.full(p.n, 1./p.n) if uniform else f.weights(p)
        base += w@x
        if mode == "both":
            gi = [group[v] for v in p.group]
            ri = [rater[v] for v in p.rater]
            for a in range(0, draws, 512):
                sub = slice(a, a+512)
                mass = (eg[sub, gi]*er[sub, ri])*w
                values[sub] += (mass@x)/mass.sum(1)[:, None]
        else:
            ids, draw = (group, eg) if mode == "group" else (rater, er)
            idx = p.group if mode == "group" else p.rater
            units, ix = np.unique(idx, return_inverse=True)
            total = np.zeros((len(units), len(names)))
            np.add.at(total, ix, w[:, None]*x)
            mass = draw[:, [ids[v] for v in units]]
            values += (mass@total)/(mass@np.bincount(ix, weights=w))[:, None]
    return summarize(values/len(keys), base/len(keys), names)


def panel(b, policy, meta):
    """Row-level grades and probabilities, conditional on one historical fit."""
    pair, full = f.actions(b)
    pv, fv = [(b.y[:, :, None]*p).sum(1) for p in [pair, full]]
    main = f.effects(pv, fv, policy)
    out = {k: v for k, v in zip(f.PRIMARY, main.T)}
    a, c = policy["utility"], policy["pdp"]
    utility = full[:, :, a]
    baseline = full[:, :, c]
    for k, j in policy.items():
        if "/" not in k:
            out["U3/"+k] = fv[:, j]
            out["U2/"+k] = pv[:, j]
    out["U3/spread"] = b.y.max(1)-b.y.min(1)
    out["U3/oracle"] = b.y.max(1)
    out["U3/random"] = b.y.mean(1)
    for prefix in f.rosters(b.judges):
        out["drop/"+prefix] = fv[:, policy[prefix+"/utility"]]-fv[:, policy[prefix+"/pdp"]]
    out["TV"] = .5*np.abs(utility-baseline).sum(1)
    out["grade"] = (abs(main[:, 0]) > f.EPS).astype(float)
    out["gain"] = np.maximum(main[:, 0], 0.)
    out["loss"] = np.maximum(-main[:, 0], 0.)
    for label, j in [("utility", a), ("pdp", c)]:
        top = full[:, :, j]
        out["tie/"+label] = (top.max(1) < 1).astype(float)
        out["first/"+label] = b.y[np.arange(b.n), top.argmax(1)]
    out["first"] = out["first/utility"]-out["first/pdp"]
    delta = np.zeros(b.n)
    for lhs, rhs in zip(f.LOCAL[1:], f.LOCAL):
        term = fv[:, policy[lhs]]-fv[:, policy[rhs]]
        out["path/"+lhs+"-"+rhs] = term
        delta += term
    assert np.allclose(delta, main[:, 0], rtol=0., atol=f.EPS)
    ctrl = meta["controls"]
    assert c == ctrl["pdp"]
    for name, values in [
            ("priority", np.asarray(ctrl["priority"])[b.s]),
            ("adjusted", np.asarray(ctrl["intercept"])[b.s]+ctrl["slope"]*b.x[:, :, c])]:
        out["U3/"+name] = (f.top(values)*b.y).sum(1)
        out["utility-"+name] = fv[:, a]-out["U3/"+name]
    return out, f.weights(b)@pv, f.weights(b)@fv


def crossover(two, three):
    """Solve strict affine inequalities over the closed unit interval."""
    assert two.shape == three.shape
    lo, hi = 0., 1.
    for x, y in zip(two, three):
        if max(x, y) <= 0:
            return None
        if min(x, y) > 0:
            continue
        if x <= 0:
            lo = max(lo, -x/(y-x))
        else:
            hi = min(hi, x/(x-y))
    if hi-lo < 1.e-12:
        return None
    return dict(lower=float(lo), upper=float(hi), zero=bool(two.min() > 0),
                one=bool(three.min() > 0))


def exposures(p, scores, policy):
    pair, full = scores
    x = pair[policy["pair"]]-pair
    z = full[policy["utility"]]-full
    return x, z


def forecast_skill(obs, histories):
    out = {}
    for i, name in enumerate(f.PRIMARY):
        data = np.array([obs[k][name] for k in sorted(obs)])
        out[name] = {}
        for est in ["crossfit", "contrasts", "zero"]:
            v = (np.array([histories[k][est][i] for k in sorted(obs)])
                 if est != "zero" else np.zeros_like(data))
            nz = (abs(v) > f.EPS) & (abs(data) > f.EPS)
            out[name][est] = dict(mean=float(v.mean()*100),
                                  mae=float(np.abs(v-data).mean()*100),
                                  comparable=int(nz.sum()),
                                  correct=int(((data*v > 0) & nz).sum()),
                                  actual=float(data.mean()*100))
    return out


def run(pairs, selection, draws=DRAWS):
    policy = selection["policies"]
    history = selection["history"]
    data = {k: pairs[k][1] for k in sorted(pairs)}
    rows, cond, detail, obs = {}, {}, {}, {}
    corners = []
    for lp, b in data.items():
        pol = policy[lp]
        r, two, three = panel(b, pol, history[lp])
        rows[lp] = r
        cond[lp] = {k: r[k] for k in f.PRIMARY}
        w = f.weights(b)
        obs[lp] = {k: float(w@v) for k, v in r.items()}
        terms = exposures(b, (two, three), pol)
        corners.append(terms)
        detail[lp] = dict(expected={k: 100*x for k, x in obs[lp].items()},
                          historical={k: (100*np.asarray(history[lp][k])).tolist()
                                      for k in ("crossfit", "contrasts")},
                          fixed_two=(two*100).tolist(), fixed_three=(three*100).tolist(),
                          half_vs_hindsight=float(50*np.min(terms[0]+terms[1])),
                          triple_shares=crossover(*terms),
                          changed={k: pol[k] != pol["utility"] for k in f.LOCAL},
                          uncertainty=linked({lp: b}, {lp: cond[lp]}, draws))
    full = linked(data, rows, draws)
    for key in full:
        assert abs(full[key]["point"]-100*np.mean([v[key] for v in obs.values()])) < 1.e-9
    effects = [full[k]["lower"] > 0 for k in f.PRIMARY]
    main = {k: full[k] for k in f.PRIMARY}
    sensitivity = {k: linked(data, cond, draws, k) for k in ["rater", "both"]}
    sensitivity["uniform"] = linked(data, cond, draws, uniform=True)
    support = {}
    for name in ("english", "czech", "nonblank", "clean"):
        d, z = {}, {}
        support[name] = {}
        for k, b in data.items():
            keep = (getattr(b, name) if name in ("nonblank", "clean")
                    else np.full(b.n, b.source == {"english": "eng_Latn", "czech": "ces_Latn"}[name]))
            if b.source == "ces_Latn":
                assert b.clean.all() and pairs[k][0].clean.all()
            support[name][k] = dict(screens=int(keep.sum()), groups=len(set(b.group[keep])))
            if keep.any():
                d[k] = b.subset(keep)
                z[k] = {key: v[keep] for key, v in cond[k].items()}
        sensitivity[name] = linked(d, z, draws) if d else None
    loo = {lp: {key: float(100*np.mean([o[key] for k, o in obs.items() if k != lp]))
                for key in f.PRIMARY} for lp in data}
    endpoint = np.mean(corners, axis=0)
    travel = dict(triple_shares=crossover(*endpoint),
                  half_common=float(50*np.min(endpoint.sum(axis=0))),
                  half_direction=float(np.mean([v["half_vs_hindsight"] for v in detail.values()])))
    assert travel["half_common"] >= travel["half_direction"]-1.e-9
    return dict(primary=main, tests=dict(primary=effects[0], width=all(effects)),
                full=full, details=detail, mobility=travel, subsets=sensitivity, support=support,
                leave_one_out=loo, forecast_skill=forecast_skill(obs, history),
                switching={k: sum(v["changed"][k] for v in detail.values()) for k in f.LOCAL},
                seed=SEED, draws=draws)


def main():
    assert __debug__
    digest = reader._sha(reader.FORECAST)
    seal = json.loads(reader.FORECAST.read_bytes())
    pairs = reader.read(assess=True)
    rec = run(pairs, seal["selection"])
    assert reader._sha(reader.FORECAST) == digest and seal["pins"] == reader.pins()
    out = dict(job=os.environ["SLURM_JOB_ID"], forecast=digest, pins=seal["pins"],
               assessment={k: b.desc() for k, (_, b) in pairs.items()}, **rec)
    save(Path(os.environ["RANK_PRIVATE"])/"screen_assessment.json", out)
    print("PASS assessment", len(pairs), rec["tests"])


if __name__ == "__main__":
    main()
