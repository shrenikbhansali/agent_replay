"""Call-level evaluation of the 945/951 paired menus and policies."""
import os,json,sys
from pathlib import Path
import numpy as np
import trace951 as t
import cxpanel as p
import cxstats as st

CONTRASTS=[
    "C-E","E-F","C-F","W-E","E_retryF-F","C_retryF-F","E_Oracle-F","E_Oracle-F_Oracle",
    "E_Both-F","E_Both-E_retryF","E_Both-C","E_Both-E_Lexical","E_Both-F_Both","E_Both-E_Oracle",
    "F_Both-F","F_Both-F_Oracle","C_Both-C","C_Oracle-E_Oracle",
    "legacyL_Both-F","legacyL_Both-E","legacyL_Both-C","legacyL_Both-E_retryF",
    "legacyL_Both-legacyL_Structure","legacyL_Both-legacyL_Lexical","legacyL_Both-legacyL_Values",
    "legacyL_Both-legacyL_Oracle","legacyL_Both-legacyD_Both","legacyL_Both-legacyF_Both",
    "legacyL_Both-E_Both","legacyL_Both-C_Both","legacyL_Lexical-C","legacyD_Both-F","legacyF_Both-F",
    "F-legacyF_Oracle","C-legacyL_Oracle"]
PAIRS=[tuple(x.split("-")) for x in CONTRASTS]
assert len(set(CONTRASTS))==len(CONTRASTS)
CORE=["F","E","C","W","F_Oracle","E_Oracle","C_Oracle","E_retryF","F_Both","E_Both","C_Both",
      "legacyD_Both","legacyF_Both","legacyR_Both","legacyL_Oracle","legacyL_Structure","legacyL_Lexical",
      "legacyL_Values","legacyL_Both",*CONTRASTS]
EXTRA=["E/old_exact","E/old_method","E/legacy_keys","F/old_exact","F/old_method","F/legacy_keys",
       "F/legal","E/legal","W/legal","C/legal","F/method","E/method","E/keys","C/method","E_Both/legal","legacyL_Both/legal"]
def load(m,s,a,src):
    path=t.OUT/m/str(s)/(a+".json")
    z=json.loads(path.read_bytes())
    assert z["model"]==m and int(z["seed"])==s and z["arm"]==a
    src[str(path.relative_to(st.ROOT))]=st.sha(path)
    for k,v in z["pins"].items():
        if k in src:assert src[k]==v
        else:assert st.sha(st.ROOT/k)==v
        src[k]=v
    return z

def scores(z):
    y={}
    for k,g in z["columns"].items():
        name,grade=k.split("/")
        y[name if grade=="exact" else k]=np.array(g,float)
    assert all(y[k].shape==(730,) and np.isin(y[k],[0,1]).all() for k in y)
    assert all((y[v]<=y[v+"_Both"]).all() for v in "FECW")
    assert all((y[v]<=y[v+"_Oracle"]).all() for v in "FECW")
    assert (y["E/old_exact"]+y["E"]<=y["E_Oracle"]).all()
    y["mixedE"]=y["E_Oracle"]-y["E"]-y["E/old_exact"]
    y["mixedF"]=y["F_Oracle"]-y["F"]-y["F/old_exact"]
    y["loss_interaction"]=y["E"]-y["F"]-(y["E_Oracle"]-y["F_Oracle"])
    return p.contrasts(y,PAIRS)

def filters(xs,trace):
    masks=p.masks(xs)
    match=np.asarray(trace["matched"],bool)
    v=np.asarray(trace["versions"])=="2"
    masks.update(match=match,mismatch=~match,v2=v,v3=~v)
    assert match.sum()==562 and len(v)==730
    return masks

def tabulate(xs,hist,trace):
    x=p.combine(hist)
    return p.all_panels(xs,x,filters(xs,trace),seed=9512026,subset=CORE+EXTRA+["mixedE","mixedF","loss_interaction"])

def main(tag,modelstring,seedstring="94301",armstring="B"):
    models=modelstring.split(",");seeds=list(map(int,seedstring.split(",")));arms=armstring.split(",")
    assert all(len(set(a))==len(a) for a in [models,seeds,arms])
    src=t.c.pins([Path(__file__),Path(p.__file__),Path(st.__file__),Path(t.__file__)])
    xs=t.z.p.data.verified()["dev_eval"]
    data={};traces={};full={}
    for m in models:
        for s in seeds:
            sig=None
            for a in arms:
                z=load(m,s,a,src)
                if sig is not None:assert z["retrieval"]==sig
                sig=z["retrieval"]
                assert not data or all(k["matched"]==z["matched"] and k["versions"]==z["versions"] for k in traces.values())
                data[m,s,a]=scores(z);traces[m,s,a]=z
                full[f"{m}_{s}_{a}"]={k:z[k] for k in ["quality","cost","retrieval"]}
    reports={};updates={}
    for key in models+["equal_model"]:
        cells=[(m,s) for m in (models if key=="equal_model" else [key]) for s in seeds]
        reports[key]={};updates[key]={}
        for a in arms:
            r=reports[key][a]=tabulate(xs,[data[m,s,a] for m,s in cells],z)
            print(key,a,{k:round(r["all"]["levels"][k]["mean"],2) for k in
                  ["F","E","C","E_retryF","E_Oracle","E_Both","legacyL_Lexical","legacyL_Both","legacyL_Oracle"]},flush=True)
        for hi,lo in [("T","B"),("U","B"),("U","T"),("AD","AT"),("AU","AT")]:
            if hi not in arms or lo not in arms:continue
            diff=[]
            for m,s in cells:
                x=data[m,s,hi];y=data[m,s,lo]
                diff.append({k:x[k]-y[k] for k in CORE+EXTRA+["mixedE","mixedF","loss_interaction"]})
            updates[key][hi+"-"+lo]=p.all_panels(xs,p.combine(diff),filters(xs,z),seed=9512026)
    st.export(st.RESULTS/"951"/(tag+".json"),dict(models=models,seeds=seeds,arms=arms,job=os.environ["SLURM_JOB_ID"],
              pins=src,fits=full,ambiguity=z["ambiguity"],reports=reports,changes=updates))
if __name__=="__main__":main(*sys.argv[1:])
