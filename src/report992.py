"""Paired evaluation of 992 training variants on the frozen 981 tasks."""
import itertools,os,sys
from pathlib import Path
import numpy as np
import report981 as ref
from report981 import p,st,r
BASE={"B","Repeat","Once","OnceMatch"}
CELLS=["Agreement","Methods","Fields","Conflict"]
def comparisons(arms):
    pairs=[]
    for q in arms:
        if q in ("Cold","Transfer","TransferAgree","Acquired"):continue
        pairs.extend((q,k) for k in ["Cold","B","Repeat","Agreement","Transfer","TransferAgree","Acquired"])
    pairs.extend(("Conflict",a) for a in ("Methods","Fields","Independent","Tenth","Quarter","All","Once","OnceMatch"))
    pairs.extend([("Once","OnceMatch"),("OnceMatch","Agreement"),("Fields","Methods"),("Independent","Tenth")])
    return [(a,b) for a,b in dict.fromkeys(pairs) if a!=b and a in arms and b in arms and
            (a not in ("B","Repeat") or b not in ({"Repeat","Agreement"} if a=="B" else {"Agreement"}))]

def verify(obs,parent):
    proof={};pair=None;targets=None
    for a,v in obs.items():
        if "details" not in v:continue
        q=v["details"];c=v["cost"];stat=q["collect"]
        assert stat==parent["collect"]
        n=stat["accepted"]
        proof[a]=dict(**c,padded=v["padded"],prep_train_s=v["prep_train_s"],seconds=v["seconds"],
                       credited=q.get("nonzero_cells"),target=q.get("targets"),physical=q.get("common"))
        if a=="B":
            assert c["steps"]==0
            continue
        assert c["steps"]==(n+3)//4 and abs(c["mass"]-n)<1e-6
        if targets is None:targets=q["targets"]
        assert targets==q["targets"]
        if a in BASE:
            assert c["n"]==c["nonzero"]==n
            continue
        assert c["n"]==8*n and q["verified"]==n
        assert c["nonzero"]==n*(2 if a in CELLS else 8 if a=="All" else 4)
        assert c["inp"]==4*q["twice_input"] and c["out"]==4*q["twice_output"]
        sig=(q["common"],v["padded"],c["inp"],c["out"],c["n"],c["steps"])
        if pair is None:pair=sig
        assert pair==sig
    return proof

def source(a,m,s,panel,src):
    if a in ("Cold","Transfer","TransferAgree","Acquired"):
        raw={"Cold":"Cold","Transfer":"Auto_Conflict","TransferAgree":"Auto_Agreement","Acquired":"B"}[a]
        return st.check(981,m,"94301",panel+"_"+raw,src)
    return st.check(992,m,s,a,src) if panel=="A" else st.check(993,m,s,panel+"_"+a,src)

def main(tag,ms,ss="99101",aa="Conflict,Agreement,B",pp="A"):
    models,seeds,arms,panels=[k.split(",") for k in (ms,ss,aa,pp)]
    assert all(len(set(x))==len(x) for x in [models,seeds,arms,panels])
    assert panels==["Natural"] or set(panels)<=set(["A","B"])
    files=[Path(__file__),Path(ref.__file__),Path(p.__file__),Path(st.__file__),r.MANIFEST,
         st.ROOT/"notes/992_pre.md",st.ROOT/"notes/993_pre.md",st.ROOT/"results/program/990/panels.json"]
    src={**r.inputs(),**{str(x.relative_to(st.ROOT)):st.sha(x) for x in files}}
    subjects={k:r.checked(k)[0] for k in panels}
    xs=[x for panel in panels for x in subjects[panel]]
    groups=[x["dialogue"] for x in xs];services=np.array([x["service"] for x in xs])
    assert len(set(groups))==len(groups)
    bins={};fits=[];ids={};cost={};pool={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);label=m+"_"+s
        parent=st.check(991,m,s,"B",src);pool[label]=parent["collect"]
        base={a:source(a,m,s,"A",src) for a in arms if a not in ("Cold","Transfer","TransferAgree","Acquired") or "A" in panels}
        cost[label]=verify({a:v for a,v in base.items() if a not in ("Cold","Transfer","TransferAgree","Acquired")},parent)
        scores={}
        for a in arms:
            vals=[]
            for panel in panels:
                z=base[a] if panel=="A" else source(a,m,s,panel,src)
                assert ids.setdefault((m,panel),z["ids"])==z["ids"]
                vals.append(ref.features(z,subjects[panel]))
            scores[a]={k:np.concatenate([v[k] for v in vals]) for k in vals[0]}
        for a,b in comparisons(arms):
            scores[a+"-"+b]={k:y-scores[b][k] for k,y in scores[a].items()}
        if set(CELLS)<=set(arms):
            for name,terms in [("interaction",{"Conflict":1,"Methods":-1,"Fields":-1,"Agreement":1}),
                              ("key",{"Conflict":.5,"Methods":-.5,"Fields":.5,"Agreement":-.5}),
                              ("method",{"Conflict":.5,"Methods":.5,"Fields":-.5,"Agreement":-.5})]:
                scores[name]={k:sum(scale*scores[a][k] for a,scale in terms.items()) for k in scores["Conflict"]}
            for k,y in scores["Conflict-Agreement"].items():
                assert np.allclose(scores["key"][k]+scores["method"][k],y)
        for name,z in scores.items():bins.setdefault(name,[]).append(z)
    result={}
    focus=["X/exact","C/exact","X-C/exact","X/reconciled","X/exact_first","X/exact8","X/exact0","X/exact1",
         "X/foreign_mean","X/valid_mean","C/exact_mean","F/exact_mean","X/exact_mean","X-F/exact_mean","X/edit","X/carry"]
    if panels!=["Natural"]:focus+=["X/roles","C/roles","X/fixed_roles","X/exact_ordered","X/exact_world0","X/exact_world1"]
    for k,v in bins.items():
        all_scores=p.combine(v);small={j:all_scores[j] for j in focus}
        out=result[k]={"all":p.batch(groups,np.ones(len(groups),bool),all_scores,seed=9812026)}
        for service in sorted(set(services)):out[service]=p.batch(groups,services==service,small,seed=9812026)
        print(k,{j:round(out["all"]["levels"][j]["mean"],2) for j in
                 ("X/exact","C/exact","X/exact_first","X/roles","X/reconciled","X/exact8","X/exact0","X/exact1") if j in small},flush=True)
    st.export(st.RESULTS/("992" if panels==["A"] else "993")/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
                fits=fits,arms=arms,panels=panels,cost=cost,pool=pool,report=result))
if __name__=="__main__":main(*sys.argv[1:])
