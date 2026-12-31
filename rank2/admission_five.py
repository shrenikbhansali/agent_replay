"""Replay identity and question-specific diagnostics on the original five tasks."""
import os,sys,json
from pathlib import Path
import numpy as np
from rank2 import discrimination as d, expansion as ex
from rank2.identity_aux import read_tables, Extended, restrict
from rank2.identity_fit import fit
from rank2.decision import save

REF=ex.DIR/"expansion_assessment.json"


def data():
    z = json.loads(ex.AUX.read_bytes())["panels"]
    tables,systems,_ = read_tables(ex.aux_grades(),z)
    v = ex.proof()
    path = ex.ROOT/".bench/rank2"/v["job"]/"components.json"
    assert ex.sha(path) == v["groups"]
    groups = np.array(json.loads(path.read_bytes())[1])
    base = Extended(groups,[b for a,b in tables.values()],ex.DRAWS,ex.SEED)
    # The original fit explicitly takes the common columns, including when
    # every column is present. Keep that layout for BLAS dot products.
    selected = {k: (restrict(a,systems),restrict(b,systems)) for k,(a,b) in tables.items()}
    return selected,systems,z,base


def provenance():
    paths = [Path(__file__),Path(d.__file__),Path(ex.__file__),ex.SEAL,ex.AUX,REF,
             *[ex.ROOT/f"rank2/{name}.py" for name in
               ("mt_eval","mt_inference","menu","identity_fit","identity_aux","identity_verify")]]
    return {str(p.resolve().relative_to(ex.ROOT)):ex.sha(p) for p in paths}


def properties(a,b,seq):
    return dict(order=seq.tolist(),systems=a.systems,
                history_em=(100*(a.w@a.y)).tolist(),assessment_em=(100*(b.w@b.y)).tolist(),
                n=len(b.w),groups=len(set(b.groups)))


def panel(a,b,seq,base,ref=None,old=None):
    picks,stats,thresholds = fit(a)
    z = properties(a,b,seq)
    z["judges"] = dict()
    z["choices"] = {k:a.judges[picks[k]] for k in ("Pair","Full")}
    pan = d.Panel(seq,b.y,base.view(b,b.w))
    common = pan.base
    all_data = {}
    used = {}
    for j,tag in enumerate(a.judges):
        meta,adjusted = d.info(a,b,j)
        assert abs(meta["pair"]-100*stats["Pair"][j]) < 1.e-9
        assert meta["threshold"] == thresholds[j]
        z["judges"][tag] = meta
        for label,x in (("raw",b.scores[:,:,j]),("adjusted",adjusted)):
            results,shares = pan.analyze(x)
            key = tag+"/"+label
            meta[label] = shares
            used[key] = x
            all_data[key]=results
    for label in ("raw","adjusted"):
        all_data["mean/"+label] = d.mean([all_data[tag+"/"+label] for tag in a.judges])
        for k,tag in z["choices"].items():
            all_data[k+"/"+label] = all_data[tag+"/"+label]
    if ref is not None:
        assert ref["locked_forecast"]["order"] == seq.tolist()
        assert picks["Pair"] == ref["locked_forecast"]["judge"]
        assert picks == old["choices"]
        for label,rname in (("raw","Pair"),("adjusted","PairOffset")):
            values = all_data["Pair/"+label]
            x = used[z["choices"]["Pair"]+"/"+label]
            assert ex.token(ex.winners(seq,x)) == ref["locked_forecast"]["hashes"][rname]
            prior = ref["profiles"][rname]
            for k,j in (("S",3),("A",-1)):
                for field,fkey in (("value","value"),("identity","shuffle")):
                    assert abs(prior[fkey][j]-values[k+"/"+field][0]) < 1.e-10
            for k,field in (("entrant","switch"),("repair","points_gained"),("damage","points_lost")):
                assert abs(values[k][0]-prior["events"][field]) < 1.e-10
    joined = dict(common)
    for k,cols in all_data.items():
        joined.update({k+"/"+name:v for name,v in cols.items()})
    for k in list(a.judges)+["Pair","Full","mean"]:
        for m in ("A","S","R","D","G"):
            for f in ("identity","signal","value"):
                delta = all_data[k+"/adjusted"][m+"/"+f]-all_data[k+"/raw"][m+"/"+f]
                joined[k+"/adjustment/"+m+"/"+f] = delta
    z["statistics"] = d.summarize(joined)
    return z,joined


def main():
    pins = provenance()
    assert __debug__
    ref = json.loads(REF.read_bytes())
    a_b,systems,old,base = data()
    results = {}
    vals = {}
    for k in ex.PRIMARY:
        a,b = a_b[k]
        assert a.systems == b.systems == systems and len(systems) == 20
        source = old[a.name]
        assert a.desc() == source["history"] and dict(b.desc(),labels=None) == source["future"]
        seq = ex.order(a)
        assert np.allclose(a.w@a.y,source["means"],atol=1.e-12,rtol=0)
        assert seq.tolist() == ref["panels"][k]["locked_forecast"]["order"], (k,seq)
        z,v = panel(a,b,seq,base,ref["panels"][k],source)
        results[k] = z
        vals[k] = v
        print("verified",k,z["choices"],flush=True)
    summary = {}
    for name,tasks in (("five",ex.PRIMARY),("three",ex.CLEAN)):
        report = d.summarize(d.mean([vals[k] for k in tasks]))
        summary[name] = report
        stats = ref["summary"][name]["statistics"]
        for k,prior in [("H","H"),("Pair/raw/S/value","S"),("Pair/raw/A/value","A"),
                        ("Pair/raw/R/value","Random4"),("Pair/adjusted/A/value","PairOffset/A"),
                        ("Pair/adjusted/S/vs_H","PairOffset/S-H")]:
            assert abs(report[k]["estimate"]-stats[prior]["estimate"]) < 1.e-9
            assert np.max(abs(np.subtract(report[k]["ci"],stats[prior]["ci"]))) < 1.e-8
    delete = {}
    for dropped in ex.PRIMARY:
        sub = d.mean([vals[k] for k in ex.PRIMARY if k!=dropped])
        delete[dropped] = d.summarize({k:v for k,v in sub.items() if k.startswith("Pair/")})
    assert pins == provenance()
    z = dict(job=os.environ["SLURM_JOB_ID"],pins=pins,seed=ex.SEED,draws=ex.DRAWS,
             panels=results,summary=summary,delete=delete)
    save(Path(os.environ["RANK_PRIVATE"])/"admission_five.json",z)
    print("PASS",len(results),summary["five"]["Pair/raw/D/signal"],flush=True)


if __name__ == "__main__":
    main()
