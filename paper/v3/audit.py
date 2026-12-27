"""Optional, local rebuild from certified score flags. No prompts, generations or test banks."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/tiebench"))
from stats import cluster_seed_bootstrap

def scores(folder, card, name, sql):
    p = ROOT / "runs/oral" / folder / name
    cert = json.loads((p / "checked.json").read_bytes())
    field = "scores" if sql else "scores_stage2"
    raw = (p / (field + ".json")).read_bytes()
    assert cert["verified"] and hashlib.sha256(raw).hexdigest() == cert[field + "_sha256"] == card["checked_score_digests"][name]
    return json.loads(raw)

def analyze(sql, reader):
    folder, filename = ("e81_bird_sameslot", "summary_ms24.json") if sql else ("e82_lcb_upgrade", "summary_in_domain_sealed_target.json")
    card = json.loads((ROOT / "results/oral" / folder / filename).read_bytes())
    panel = card["k2_same_slot" if sql else "readers"][reader]
    prim = panel["primary_I" if sql else "primary_upgrade_interaction"]
    ref = prim["I_full_workload_pp"]
    seed = 20999 if sql else 17999
    data = {}
    views = ["orig_s1", "orig_s2", "upg_s1", "upg_s2"]
    for arm in panel["arms"]:
        for s in panel["arms"][arm]["seeds"]:
            name = f"k2_ms24_{reader}_{arm}_s{s}" if sql else f"lcb_in_domain_{reader}_{arm}_s{s}__sealed_target"
            data[arm,s] = scores(folder, card, name, sql)
    refrows = next(iter(data.values()))["orig_s1"]
    ids = [r["id"] for r in refrows]
    clusters = [r["db_id" if sql else "contest_id"] for r in refrows]
    assert len(set(ids)) == len(ids) == ref["n_items"]
    for d in data.values():
        assert all([r["id"] for r in d[v]] == ids for v in views)
    delta = np.array([int(r["ok_upg" if sql else "ok_replacement"])-int(r["ok_qwen3" if sql else "ok_incumbent"]) for r in refrows])
    assert sum(delta == 1) == prim["n_newly_solved"] and sum(delta == -1) == prim["n_newly_lost"]
    def matrix(arm, flag):
        return np.asarray([[[r[flag] for r in data[arm,s][v]] for v in views] for s in panel["arms"][arm]["seeds"]],dtype=float)
    def contrast(x):
        # dimensions: training rule x seed x (old1,old2,new1,new2) x question
        y = x[0] - x[1]
        return (y[:,2]-y[:,0]-y[:,3]+y[:,1]) / 2
    def boot(x):
        r = cluster_seed_bootstrap(x, clusters, scale=100., n_draws=10000, seed=seed)
        return [r["point"], *r["ci95"]]
    arms = ("first","last")
    key = "correct" if sql else "all_pass"
    y = np.stack([matrix(a,key) for a in arms])
    i = contrast(y)
    assert np.allclose(boot(i), [ref["point"], *ref["ci95"]])
    out = {k:boot(i*(delta == sign)) for k, sign in (("gain",1),("loss",-1),("same",0))}
    assert np.isclose(sum(row[0] for row in out.values()), ref["point"])
    out["cells"] = (100*y.mean(axis=(1,3))).tolist()
    out["copy"] = {}
    for a in panel["arms"]:
        m = matrix(a,key)
        if not sql:
            c = np.maximum(matrix(a,"exact_copy_slot1"), matrix(a,"exact_copy_slot2"))
            out["copy"][a] = (100*c.mean(axis=(0,2))).tolist()
        out[a] = [100*m[:,:2].mean(), 100*m[:,2:].mean(), 100*min(m[:,2:].mean(axis=(0,2))), 100*(m[:,2]*m[:,3]).mean(), 100*matrix(a,"prompt_truncated").mean()]
    if not sql:
        flags = np.stack([np.maximum(matrix(a,"exact_copy_slot1"), matrix(a,"exact_copy_slot2")) for a in arms])
        out["correct_copy"] = boot(contrast(y*flags))
        out["correct_other"] = boot(contrast(y*(1-flags)))
        assert np.isclose(out["correct_copy"][0]+out["correct_other"][0],ref["point"])
        # Use the original registered bootstrap stream for the accuracy comparison.
        reg = panel["practical_redraw_vs_logged"]["upg_A_redraw_minus_logged_pp"]
        out["redraw_vs_logged"] = [reg["point"], *reg["ci95"]]
        assert np.isclose(reg["point"],100*(matrix("redraw",key)-matrix("logged",key))[:,2:].mean())
        policy_pair = np.stack([matrix(a,key) for a in ("logged","redraw")])
        checks = [panel["arms"][a]["G_slot1_minus_slot2_pp"]["point"] for a in ("logged","redraw")]
    else:
        k4 = card["k4_same_slot"][reader]["arms"]
        k4_views = ["slot0_orig","slot3_orig","slot0_upg","slot3_upg"]
        def k4mat(a):
            ms=[]
            for s in k4[a]["seeds"]:
                d = scores(folder,card,f"k4_ms24_{reader}_{a}_s{s}",True)
                assert all([r["id"] for r in d[v]] == ids for v in k4_views)
                ms.append([[r["correct"] for r in d[v]] for v in k4_views])
            return np.array(ms, dtype=float)
        policy_pair = np.stack([k4mat(a) for a in ("logged","m1_redraw")])
        checks = [k4[a]["slot0_minus_slot3_gain_pp"]["point"] for a in ("logged","m1_redraw")]
    out["gap_reduction"] = boot(2*contrast(policy_pair))
    assert np.isclose(out["gap_reduction"][0], checks[0]-checks[1])
    return out

if __name__ == "__main__":
    tables = {domain:{m:analyze(domain=="sql",m) for m in ["o37","qwen3"]} for domain in ["sql","python"]}
    out = Path(__file__).with_name("derived.json")
    if "--check" in sys.argv:
        assert json.loads(out.read_text()) == tables
    else:
        out.write_text(json.dumps(tables,indent=2,sort_keys=True)+"\n")
