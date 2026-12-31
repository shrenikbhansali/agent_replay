"""Pre-specified secondary passage controls. Requires the public HELM results."""
import json
import os
from pathlib import Path

import numpy as np

from rank2 import bag_score as score, bag_stage as stage, helm_panel as p, helm_assess as ha
from rank2.acquire import sha, ROOT
from rank2.decision import save
from rank2.expansion import winners, grade, token
from rank2.identity_aux import compare

MAIN = stage.DIR / "helm_assessment.json"
CONTRASTS = ("eb", "eu", "bu", "bq", "uq", "eq", "ew")
ARMS = "qewbu"


def inputs(b):
    stage_report, ids = stage.enrollment()
    assert stage_report["source"]["mapping"] == stage_report["mapping"]
    keep = ~np.asarray(ids["select"])
    assert np.array_equal(np.asarray(ids["indices"])[keep], b.index)
    fit = np.ones(len(b.index), bool)
    x = {k: {} for k in ARMS}
    for t in p.DIRECT:
        for fn, expected, keys in [(score, "bu", "bu"), (p.s, p.SUITES, ["cq", "ce", "cw"])]:
            raw, rec = fn.process(t)
            assert list(raw) == list(expected) and rec == json.loads(fn.report(t).read_bytes())
            for key in keys:
                assert rec["cells"][key]["parity"]["pearson"] >= .98
                data, length = raw[key]
                if fn is p.s:
                    assert np.array_equal(data[keep], b.scores[key][t])
                k = key[-1]
                x[k][t] = data[keep]
                if k != "w":
                    fit &= (length[keep] <= p.CAP).all(axis=1)
    return x, fit


def choices(x, order, lock):
    out = {}
    for k in ARMS:
        out[k] = {}
        for t in p.DIRECT:
            ids = winners(order, x[k][t])
            if k in "qew":
                assert token(ids) == lock["actions"]["c"+k]["actions"][t]
            out[k][t] = ids[:, [3, -1]]
    return out


def outcomes(y, act, judge):
    g = {k: grade(y, act[k][judge]) for k in ARMS}
    r = {}
    def exchanges(key, u, v, a, z):
        r[key+"/system"] = (a != z).astype(float)
        r[key+"/grade"] = (u != v).astype(float)
        r[key+"/up"] = (u > v).astype(float)
        r[key+"/down"] = (u < v).astype(float)
        assert np.all(r[key+"/system"] >= r[key+"/grade"])
        assert np.array_equal(r[key+"/grade"], r[key+"/up"]+r[key+"/down"])
    for k, data in g.items():
        s, a = data.T
        r[k+"/S"], r[k+"/A"], r[k+"/D"] = s, a, a-s
        exchanges(k+"/D", a, s, *act[k][judge][:, ::-1].T)
    for i, j in CONTRASTS:
        for key in "SAD":
            r[i+j+"/"+key] = r[i+"/"+key]-r[j+"/"+key]
        for col, key in enumerate("SA"):
            exchanges(i+j+"/"+key, g[i][:, col], g[j][:, col],
                      act[i][judge][:, col], act[j][judge][:, col])
        assert np.allclose(r[i+j+"/D"], r[i+j+"/A"]-r[i+j+"/S"], atol=1.e-12, rtol=0.)
    return r


def analyze(b, act, fit, published, draws=ha.DRAWS):
    panels = {}
    assert b.signature() == published["assessment"]
    for metric, y in b.grades["c"].items():
        by = {tag: outcomes(y, act, tag) for tag in p.DIRECT}
        by["direct"] = ha.combine_groups(by)
        rows = {tag+"/"+name: v for tag, cells in by.items() for name, v in cells.items()}
        link = {name: v for name, v in rows.items() if "/ew/" in name}
        result = {}
        for mask, ok in [("all", np.ones(len(y), bool)), ("fit", fit)]:
            result[mask] = ha.subset(b, rows, ok, draws=draws)
            result[mask+"_linked"] = ha.subset(b, link, ok, donor=True, draws=draws)
        main = published["metrics"][metric]
        for t in by:
            for k in "qew":
                for d in "SAD":
                    compare(result["all"]["estimates"][t+"/"+k+"/"+d],
                            main["all"]["c"+k+"/"+t+"/"+d])
        compare(result["all_linked"]["estimates"]["direct/ew/D"],
                main["subsets"]["linked"]["estimates"]["lm_D_E-W"])
        panels[metric] = result
    return panels


def provenance():
    files = [Path(__file__), Path(score.__file__), stage.MANIFEST, stage.PLAN, MAIN, p.LOCK]
    files.extend(score.report(t) for t in p.DIRECT)
    files.extend(score.e.target(t) for t in p.DIRECT)
    return {str(f.resolve().relative_to(ROOT)): sha(f) for f in files}


def main():
    assert __debug__
    src = provenance()
    published = json.loads(MAIN.read_bytes())
    assert published["forecast"] == sha(p.LOCK) and published["pins"] == p.pins()
    assert published["draws"] == ha.DRAWS and published["seed"] == ha.SEED
    a, b, digest, lock = p.assess()
    x, fit = inputs(b)
    act = choices(x, np.asarray(lock["selection"]["c"]["order"]), lock)
    panels = analyze(b, act, fit, published)
    assert provenance() == src and digest == sha(p.LOCK) and p.pins() == lock["pins"]
    receipt = {k: {t: token(ids) for t, ids in v.items()} for k, v in act.items()}
    out = dict(job=os.environ["SLURM_JOB_ID"], forecast=digest, pins=src, actions=receipt,
               seed=ha.SEED, draws=ha.DRAWS, metrics=panels)
    save(stage.private()/"bag_assessment.json", out)
    print("PASS", len(panels), len(b.index), int(fit.sum()), len(act))


if __name__ == "__main__":
    main()
