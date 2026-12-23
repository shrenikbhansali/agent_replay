"""Three-factor paired causal decomposition using matched 974 endpoints and 982 interior."""
import itertools,os,sys
from pathlib import Path
import numpy as np
import report974 as ref
from report974 import p,st,data

CELLS=["none","M","K","R","MK","MR","KR","MKR"]
RANDOM=["RandomK","RandomMK"]
SUBSET=ref.FOCUS+["keysX","valuesX","total","methodX","methodC","demoMethodX","demoKeyX"]

def take(a,m,s,src):
    if a in ("none","MKR"):
        return st.check(974,m,s,"Auto_"+("Conflict" if a=="MKR" else "Agreement"),src)
    return st.check(982,m,s,a,src)

def confirm(obs):
    t=obs["none"]
    sc=None;proof={}
    for a,z in obs.items():
        for k in ("common","targets","collect","dictionary","eval_hash","version"):
            assert t["details"][k]==z["details"][k],(a,k)
        assert t["padded"]==z["padded"]
        for k in ["inp","out","n","steps"]:assert z["cost"][k]==t["cost"][k],(a,k)
        assert abs(z["cost"]["mass"]-t["cost"]["mass"])<1e-5
        assert t["current"]["info"]==z["current"]["info"]
        assert t["current"]["inputs"]==z["current"]["inputs"] and t["legacy"]["inputs"]==z["legacy"]["inputs"]
        details=z["details"]
        if a not in ("none","MKR"):
            stats=details["stats"]
            mass=np.array([sum(t for k,t in stats["mass"].items() if k.startswith(g+"_")) for g in "MKR"])
            sig=[details["tags"],stats["counts"],np.round(mass,6).tolist()]
            if sc is not None:assert sc==sig
            sc=sig
            assert sum(details["stats"]["counts"].values())*2==z["cost"]["out"]
            if a.startswith("Random") and a[6:] in obs:
                assert obs[a[6:]]["details"]["stats"]["form"]==details["stats"]["form"]
        proof[a]=dict(cost=z["cost"],seconds=z["seconds"],prep_train_s=z["prep_train_s"],
                      padded=z["padded"],peak=z["peak"],common=details["common"],
                      stats=details.get("stats"),tags=details.get("tags"),credit=details.get("credit"))
    assert len({z["details"].get("credit",a) for a,z in obs.items()})==len(obs)
    return proof

def name(chars):
    return "".join(x for x in "MKR" if x in chars) or "none"

def pairs(arms):
    comp=[(a,"none") for a in arms if a!="none"]
    comp+=[(a,"MKR") for a in arms if a not in ("MKR","none")]
    comp+=[(r[6:],r) for r in RANDOM]
    comp+=[("K","R"),("K","M"),("MK","K"),("MK","R"),("KR","K"),("MR","M"),("MK","M")]
    return [(a,b) for a,b in comp if a in arms and b in arms]

def decompose(vals):
    # vals maps subset to an array of arbitrary shape including items.
    out={}
    for a,b in pairs(vals):out[a+"-"+b]=vals[a]-vals[b]
    if not set(CELLS)<=set(vals):return out
    phi={x:np.zeros_like(vals["none"],dtype=float) for x in "MKR"}
    for order in itertools.permutations("MKR"):
        for j,g in enumerate(order):
            phi[g]+=(vals[name(order[:j+1])]-vals[name(order[:j])])/6.
    assert np.allclose(sum(phi.values()),out["MKR-none"])
    delta={}
    for a in CELLS[1:]:
        delta[a]=vals[a]-vals["none"]-sum(t for b,t in delta.items() if set(b)<set(a))
    assert np.allclose(sum(delta.values()),out["MKR-none"])
    for g,x in phi.items():
        out["shapley_"+g]=x
        assert np.allclose(x,sum(z/len(a) for a,z in delta.items() if g in a))
        out["leave_"+g]=vals["MKR"]-vals[name(set("MKR")-{g})]
    for g,x in delta.items():
        if len(g)>1:out["interaction_"+g]=x
    return out

def main(tag,ms,ss="94301",aa=",".join(CELLS+RANDOM)):
    models,seeds,arms=[k.split(",") for k in (ms,ss,aa)]
    assert all(len(q)==len(set(q)) for q in [models,seeds,arms]) and set(arms)<=set(CELLS+RANDOM)
    assert {"none","MKR"}<=set(arms)
    src={str(pth.relative_to(st.ROOT)):st.sha(pth) for pth in
         map(Path,[__file__,ref.__file__,p.__file__,st.__file__,data.OUT/"checked.json",st.ROOT/"notes/982_pre.md"])}
    xs=data.verified()["dev_eval"];fits=[];proof={};bins={};info=None
    for m,s in itertools.product(models,seeds):
        obs={a:take(a,m,s,src) for a in arms}
        proof[m+"_"+s]=confirm(obs);fits.append([m,s])
        if info is None:info=obs["none"]["current"]["info"]
        assert info==obs["none"]["current"]["info"]
        y={a:ref.metrics(z) for a,z in obs.items()}
        keys=list(y["none"])
        mats={a:np.stack([v[k] for k in keys]) for a,v in y.items()}
        y.update({a:dict(zip(keys,z,strict=True)) for a,z in decompose(mats).items()})
        for a,v in y.items():bins.setdefault(a,[]).append(v)
    report={}
    for k,v in bins.items():
        result=report[k]=p.all_panels(xs,p.combine(v),seed=9822026,subset=SUBSET)
        print(k,{n:round(result["all"]["levels"][n]["mean"],2) for n in ("X","C","joint","alignedX","D","L","shownX")},flush=True)
    st.export(st.RESULTS/"982"/(tag+".json"),dict(pins=src,job=os.environ["SLURM_JOB_ID"],arms=arms,
              fits=fits,proof=proof,report=report,full=set(CELLS)<=set(arms)))
if __name__=="__main__":main(*sys.argv[1:])
