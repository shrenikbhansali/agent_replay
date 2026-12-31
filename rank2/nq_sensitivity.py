"""Exploratory. Stress evaluation scores with arbitrary slot noise at fixed historical fits."""
import json
import os
from pathlib import Path

import numpy as np

from rank2 import helm_panel as p, helm_assess as h, helm_fit as f
from rank2.acquire import sha, ROOT
from rank2.decision import save

BASE = ROOT/"rank2/evidence"
MAIN = BASE/"helm_assessment.json"
RADII = (0., .0625, .125, .25, .5, 1., 2.)


def range_d(x, y, radius=0., width=4):
    """Exact extrema allowing arbitrary top priority consistent across both nested menus."""
    assert radius >= 0 and x.shape == y.shape and 0 < width < x.shape[1]
    s = x[:, :width]
    active = (s+radius) >= (s-radius).max(axis=1, keepdims=True)
    allowed = (x+radius) >= (x-radius).max(axis=1, keepdims=True)
    incumbent = allowed[:, :width].any(axis=1)
    outside = allowed[:, width:]
    def bounds(g, ok):
        return np.where(ok, g, np.inf).min(axis=1), np.where(ok, g, -np.inf).max(axis=1)
    lo, hi = bounds(y[:, :width], active)
    poor, best = bounds(y[:, width:], outside)
    lower, upper = poor-hi, best-lo
    lower[incumbent] = np.minimum(0., lower[incumbent])
    upper[incumbent] = np.maximum(0., upper[incumbent])
    assert np.isfinite(lower).all() and np.isfinite(upper).all()
    assert (lower <= upper).all()
    return lower, upper


def static_history(a, lock):
    out = {}
    for m in "co":
        y = a.y[m]
        count = y.shape[1]
        ties = ((y.sum(1)**2+(count-y.sum(1))**2)-count)/(count*(count-1))
        level = float(a.w@ties)
        fields = {}
        for typ in ("rm", "direct"):
            z = lock["selection"][m][typ]
            for j, t in enumerate(z["tags"]):
                x = a.scores[m+"q"][t]
                mx = float(np.ptp(x, axis=1).max())
                fields[t] = dict(agreement=z["agreement"][j], threshold=z["threshold"][j],
                                 range=mx, all_tied=bool(z["threshold"][j] >= mx),
                                 excess=z["agreement"][j]-level)
        out[m] = dict(all_tied=level, fields=fields)
    return out


def noise(b, lock, cap):
    out = {}
    for k in p.SUITES:
        y = b.y[k[0]]
        seq = np.array(lock["selection"][k[0]]["order"])
        pairs = []
        for t in p.DIRECT:
            x = b.scores[k][t]
            ids = f.winners(seq, x)
            assert f.token(ids) == lock["actions"][k]["actions"][t]
            val = f.grade(y, ids[:, [3, -1]])
            delta = val[:, 1]-val[:, 0]
            rad = cap[t][k] if isinstance(cap, dict) else cap
            lo, hi = range_d(x[:, seq], y[:, seq], rad)
            assert np.all(lo <= delta) and np.all(delta <= hi)
            pairs.append([lo, hi])
        m, n = np.mean(pairs, axis=0)
        out[k+"_lo"], out[k+"_hi"] = m, n
    for lhs, rhs in [("ce", "cq"), ("ce", "cw"), ("oe", "oq")]:
        key = lhs+"-"+rhs
        out[key+"_lo"] = out[lhs+"_lo"]-out[rhs+"_hi"]
        out[key+"_hi"] = out[lhs+"_hi"]-out[rhs+"_lo"]
    return out


def lexical(a, b, lock):
    local = {}
    for k in p.SUITES:
        y = b.y[k[0]]
        z = f.action(a, b, lock["selection"][k[0]], k)
        assert z["detail"]["actions"] == lock["actions"][k]["actions"]
        data = {}
        for t, ids in z["simple"].items():
            data[t] = f.grade(y, ids[:, [3, -1]])
        for base in ("", "_offset"):
            data["direct"+base] = np.mean(
                [f.grade(y, z["fixed"][t+base][:, [3, -1]]) for t in p.DIRECT], axis=0)
        for t in data:
            for j in ("direct", "direct_offset", "plurality"):
                if t == j:
                    continue
                s, v = (data[t]-data[j]).T
                for u, value in [("S", s), ("A", v), ("D", v-s)]:
                    local[k+"/"+t+"-"+j+"/"+u] = value
        for t in ("direct", "direct_offset"):
            z0 = data[t]
            local[k+"/"+t+"/A-vs-H"] = z0[:, 1]-y[:, z["order"][0]]
    return local


def main():
    assert __debug__
    auth = json.loads((BASE/"helm_agree.json").read_bytes())
    assert sha(MAIN) == auth["assessment"] and sha(p.LOCK) == auth["forecast"]
    a, b, digest, lock = p.assess()
    assert json.loads(MAIN.read_bytes())["assessment"] == b.signature()
    weights, draws = h.weights(b.groups)
    caps = {t: {k: v["parity"]["max_abs"] for k, v in json.loads(p.s.report(t).read_bytes())["cells"].items()}
            for t in p.DIRECT}
    ranges = {str(k): h.columns(noise(b, lock, k), weights, draws) for k in RADII}
    ranges["native_max"] = h.columns(noise(b, lock, caps), weights, draws)
    controls = h.columns(lexical(a, b, lock), weights, draws)
    report = dict(job=os.environ["SLURM_JOB_ID"], assessment=auth["assessment"], forecast=digest,
                  seed=h.SEED, draws=h.DRAWS, code=sha(Path(__file__)), history=static_history(a, lock),
                  ranges=ranges, caps=caps, controls=controls)
    save(Path(os.environ["RANK_PRIVATE"])/"nq_sensitivity.json", report)
    print("PASS", len(ranges), len(controls))


if __name__ == "__main__":
    main()
