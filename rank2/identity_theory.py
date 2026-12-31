"""Exploratory, aggregate-only diagnostics for the identity study.

Run with python3 -B -m rank2.identity_theory [--detail] [--json].
Reads the three historical aggregate locks and the aggregate primary report.
No archive imports. No job submission. No new empirical records.

The correction was designed after inspecting the primary report. It is not
part of any preregistered test. Only the historical panel means, group
counts, locked forecasts and unlabeled full-menu shares enter predict().
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from math import comb, erf, sqrt
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("Shares", "Peers", "HalfPeers", "Project", "Pool", "Scale")
CONTRASTS = ("H-P", "O-P")
SOURCES = ("w26", "mist", "rbench")


def dot(a, b):
    assert len(a) == len(b)
    return sum(x * y for x, y in zip(a, b))


def center(x):
    avg = fmean(x)
    return [t - avg for t in x]


def load():
    locks = {}
    for source in SOURCES:
        data = json.loads((ROOT / "prereg" / ("rank2_identity_" + source + ".json")).read_text())
        assert data["sealed"] and data["source"] == source
        for name, z in data["panels"].items():
            assert z["future"]["labels"] is None
            locks[name] = z
    report = json.loads((ROOT / "rank2/evidence/identity_assess.json").read_text())
    assert set(locks) == set(report["panels"])
    return locks, report


def share_view(panel):
    return dict(zip(panel["rules"], panel["shares"]))


def profiles(name, locks):
    """Historical profiles only. Borrow on the exact common system roster."""
    own = locks[name]
    x = own["means"]
    peers = [a for n, a in locks.items() if n != name and a["task"] == own["task"]]
    if not peers:
        return {method: x for method in METHODS}, dict(peers=0, common=0, weight=1.)
    labels = own["systems"]
    other = [dict(zip(z["systems"], center(z["means"]))) for z in peers]
    ids = [i for i, s in enumerate(labels) if all(s in u for u in other)]
    assert len(ids) >= 4 and len(ids) == len(set(labels[i] for i in ids))
    observation = [x[i] for i in ids]
    local = center(observation)
    target = center([fmean(a[labels[i]] for a in other) for i in ids])
    residual = [a - b for a, b in zip(local, target)]
    # Plug-in Bernoulli dispersion proxy, averaged over the whole own roster.
    # This is neither an empirical variance nor a statistical upper interval.
    proxy = fmean(v * (1. - v) for v in x) / own["history"]["groups"]
    norm = dot(residual, residual)
    weight = max(0., 1. - (len(ids) - 3) * proxy / norm) if norm else 0.
    proj = max(0., dot(local, target) / dot(target, target)) if dot(target, target) else 0.
    scale = min(1., dot(target, target) / dot(local, local)) if dot(local, local) else 1.
    weights = dict(Shares=(1., 0.), Peers=(0., 1.), HalfPeers=(.5, .5),
                   Project=(0., proj), Pool=(weight, 1. - weight), Scale=(scale, 0.))
    out = {}
    for method, (self_w, peer_w) in weights.items():
        v = list(x)
        for j, s in enumerate(ids):
            v[s] = fmean(observation) + self_w * local[j] + peer_w * target[j]
        out[method] = v
    return out, dict(peers=len(peers), common=len(ids), weight=weight, proxy=proxy)


def predict(name, locks, shares):
    """Deliberately separates prediction from grade-based assessment."""
    z = locks[name]
    h = z["system"]
    x = z["means"]
    forecasts = z["forecast"]["gaps"]
    hp, op = forecasts["Shares"]
    m, meta = profiles(name, locks)
    t = len(x)
    order = sorted(range(t), key=lambda s: (s != h, -x[s]))
    out = {}
    for method, v in m.items():
        delta = [100 * (a - b) for a, b in zip(v, x)]
        p = dot(delta, shares["Pair"])
        o = dot(delta, shares["PairOffset"])
        adj = (hp + delta[h] - p, op + o - p)
        raw = []
        for j, val in enumerate(z["training"]["Full"]):
            # No historical shares for these judges in the aggregate locks.
            # Start from Training and adjust only the profile term.
            raw.append(100 * (x[h] - val) + delta[h] - dot(delta, shares[f"Raw{j}"]))
        width = []
        for k, field in [(2, "Two"), (8, "Eight")]:
            w = [comb(t - r - 1, k - 1) / comb(t, k) for r in range(t)]
            hist = dot(w, [v[i] for i in order])
            width.append(100 * (hist - z["training"][field][z["choices"]["Pair"]]))
        out[method] = dict(gaps=adj, raw=raw, smaller=width)
    assert all(abs(a - b) < 1e-8 for a, b in zip(out["Shares"]["gaps"], forecasts["Shares"]))
    j = z["choices"]["Pair"]
    assert abs(out["Shares"]["raw"][j] - forecasts["Training"][0]) < 1e-8
    return dict(predictions=out, meta=meta, locked=forecasts)


def grade(panel, rule, index=-1):
    return panel["widths"]["grade"][panel["rules"].index(rule)][index]


@lru_cache(None)
def gaussian_max(k):
    """Midpoint quadrature of the two standard-normal survival integrals."""
    total = 0.
    for j in range(9500):
        cdf = (1 + erf((j + .5) * .001 / sqrt(2))) * .5
        total += 1. - cdf**k - (1 - cdf)**k
    return .001 * total


def exposure(panel, z, rule):
    """Full-width moments, in points except probability."""
    j = panel["rules"].index(rule)
    q = panel["shares"][j]
    x = z["means"]
    h = z["system"]
    observed = grade(panel, rule) - grade(panel, "History")
    m0 = 100 * (x[h] - dot(q, x))
    m1 = grade(panel, "History") - panel["widths"]["mix"][j][-1]
    signal = panel["widths"]["signal"][j][-1]
    assert abs(signal - m1 - observed) < 1e-8
    assert abs(1 - q[h] - panel["counts"][j][0]) < 1e-8
    return dict(change=1 - q[h], historical_cost=m0, realized_cost=m1,
                targeting=signal, over_history=observed)


def accuracy(rows):
    """Each row contains (weight, prediction of incumbent advantage, truth)."""
    assert abs(sum(w for w, _, _ in rows) - 1) < 1e-8
    return dict(bias=sum(w * (a - b) for w, a, b in rows),
                mae=sum(w * abs(a - b) for w, a, b in rows),
                rmse=sqrt(sum(w * (a - b)**2 for w, a, b in rows)),
                hits=sum(int(a * b > 0 and abs(b) > 1e-9) for _, a, b in rows),
                count=len(rows),
                regret=sum(w * (max(0., b) - b * (a > 0)) for w, a, b in rows))


def combine(weights, locks, panels, forecast):
    names = list(weights)
    def avg(func):
        return sum(weights[n] * func(n) for n in names)
    gaussian = {}
    for left, right in (("History", "Pair"), ("PairOffset", "History")):
        def contrast(n, j):
            return grade(panels[n], left, j) - grade(panels[n], right, j)
        gaussian[left + "-" + right] = dict(
            pair=avg(lambda n: contrast(n, 0)), full=avg(lambda n: contrast(n, -1)),
            implied=avg(lambda n: contrast(n, 0) * gaussian_max(panels[n]["ks"][-1])
                        / gaussian_max(2)),
            reversals=sum(contrast(n, 0) * contrast(n, -1) < -1.e-10 for n in names))
    def truth(n, key):
        return panels[n]["effects"][key]["estimate"]
    def pred(n, method):
        if method in ("Training", "CV", "Half", "Zero"):
            return forecast[n]["locked"][method]
        return forecast[n]["predictions"][method]["gaps"]
    study = {}
    for method in ("CV", "Training", "Half", "Zero") + METHODS:
        study[method] = {
            key: accuracy([(weights[n], pred(n, method)[i], truth(n, key)) for n in names])
            for i, key in enumerate(CONTRASTS)}
    hist = {}
    for policy in ("Pair", "PairOffset", "Rich", "Bonus"):
        vals = {n: exposure(panels[n], locks[n], policy) for n in names}
        hist[policy] = {k: avg(lambda n: vals[n][k]) for k in vals[names[0]]}
    for policy in ("Pair", "PairOffset"):
        a = hist[policy]
        a["old_signal"] = a["historical_cost"] - avg(
            lambda n: pred(n, "Shares")[0]
            - (pred(n, "Shares")[1] if policy == "PairOffset" else 0.))
        a["cost_bias"] = a["historical_cost"] - a["realized_cost"]
        a["signal_bias"] = a["old_signal"] - a["targeting"]
    bands = {}
    for name in ("suppressed", "retained"):
        x = {k: (hist["Rich"][k] - v if name == "suppressed" else v)
             for k, v in hist["Bonus"].items()}
        if x["change"] > 1e-10:
            x.update({k: v / x["change"] for k, v in x.items() if k != "change"})
            x["min_forecast_error"] = (10 if name == "retained" else 0) - x["over_history"]
            x["max_forecast_error"] = (10 - x["over_history"]) if name == "suppressed" else None
        bands[name] = x
    # The all-raw transfer check never assumes access to grades before decisions.
    # Selection regret compares with the strongest raw judge on the assessment side.
    raw = {}
    for method in ("Shares", "Pool"):
        methods = {}
        for group in ("all", "except_pair", "full"):
            sample, regret = [], 0.
            for n in names:
                z = locks[n]
                inds = list(range(len(z["judges"])))
                if group == "except_pair":
                    inds.remove(z["choices"]["Pair"])
                if group == "full":
                    inds = [z["choices"]["Full"]]
                fc = forecast[n]["predictions"][method]["raw"]
                y = panels[n]["history_vs_raw"]
                for j in inds:
                    sample.append((weights[n] / len(inds), fc[j], y[j]))
                j = min(inds, key=lambda t: (fc[t], t))
                regret += weights[n] * (y[j] - min(y[v] for v in inds))
            methods[group] = dict(accuracy(sample), choose_regret=regret)
        raw["Training" if method == "Shares" else "TrainingPlusPool"] = methods
    curves = {}
    for method in ("Training", "Shares", "Pool"):
        by_width = {}
        for k, idx in [(2, 0), (8, 1)]:
            rows = []
            for n in names:
                v = forecast[n]["predictions"]["Pool" if method == "Pool" else "Shares"]
                actual = truth(n, "H-P") - (grade(panels[n], "History", [0, 2][idx])
                                               - grade(panels[n], "Pair", [0, 2][idx]))
                if k == 2:
                    assert abs(actual - truth(n, "T-2")) < 1e-8
                rows.append((weights[n], pred(n, method)[0] - v["smaller"][idx], actual))
            by_width[str(k)] = accuracy(rows)
        curves[method] = by_width
    return dict(n=len(names), forecasts=study, components=hist, bands=bands, raw=raw,
                growth=curves, gaussian=gaussian)


def run():
    locks, data = load()
    panels = data["panels"]
    forecast = {n: predict(n, locks, share_view(panels[n])) for n in locks}
    out = {}
    for key, g in data["summary"].items():
        summary = combine(g["weights"], locks, panels, forecast)
        for method in ("CV", "Training", "Shares"):
            frozen = g["predictions"][method]
            for field, ref in (("bias", "bias"), ("mae", "absolute"), ("regret", "regret")):
                for j, endpoint in enumerate(CONTRASTS):
                    a = summary["forecasts"][method][endpoint][field]
                    assert abs(a - frozen[ref][j]) < 1e-8
        out[key] = summary
    # Panels here are scalar summaries. Do not write individual answers or grades.
    details = {n: dict(weights=forecast[n]["meta"],
                       hp=forecast[n]["predictions"]["Pool"]["gaps"][0],
                       actual=panels[n]["effects"]["H-P"]["estimate"])
               for n in locks}
    return dict(summary=out, details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    data = run()
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    for name in ["main", "w26", "mist", "oeg", "xlsum", "rbench"]:
        group = data["summary"][name]
        print(name, "H-P", "bias", "MAE", "RMSE", "hits", "n", "regret")
        for key, scores in group["forecasts"].items():
            print(key, *(round(v, 3) for v in scores["H-P"].values()))
        print("bonus bands", group["bands"])
    if args.detail:
        for n, z in data["details"].items():
            print(n, z["weights"]["weight"], z["hp"], z["actual"])


if __name__ == "__main__":
    main()
