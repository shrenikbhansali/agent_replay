"""Isolate the choice of earlier source within duplicate answers from one strong collector."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import expert1102 as t
from expert1102 import c,rule,mat,hx,sha,read,full,base,ROOT,MODELS
import report1099 as earlier
from report1099 import prior,b,p,st,geo
HERE=Path(__file__).resolve()
def audit(k,z,m,policy,data,src,fixed,coordinated):
    study=1102;teacher=t.TEACHER[k];s=rule.SEEDS[z["domain"]]
    if policy=="Full":
        return earlier.audit(k,z,m,teacher,"Full",data,src,fixed,{})
    a=k+"_"+policy
    if k=="S":body=b.load(study,m,s,a,src,t)
    elif k=="G":body=geo.load(study,m,s,a,src)
    else:body=st.check(study,m,s,a,src)
    proof=read(c.dest(study,m,s,a)/"checked.json")
    folder=c.folder(study,m,s,a,proof["gpu"]);log=folder/"sealed.json"
    path=folder/("executed_"+proof["cpu"]+".json")
    assert proof["sealed"]==sha(log)
    seal=read(log)
    assert seal["hashes"]==t.assets(folder) and seal["job"]==proof["gpu"]
    assert seal["sig"]["arm"]==a and seal["sig"]["job_lock"]==z["job"] and seal["sig"]["study"]==z["domain"]
    for file in (t.HERE,t.DOC,full.HERE,full.DOC,base.HERE,rule.HERE,mat.HERE,mat.doc(z["domain"])):
        assert seal["sig"]["files"][str(file.relative_to(ROOT))]==sha(file)
    assert seal["sig"]["files"]["results/program/"+str(z["domain"])+"/locked.json"]==base.LOCK[z["domain"]]
    src.update(c.pins([log]));src.update(seal["hashes"])
    assert body["initial"]==seal["initial"] and body["steps"]==seal["steps"]
    info=body["details"];assert info==seal["details"]
    idx=earlier.order(k,z,s,data)
    texts,file=t.raw(z,teacher);src.update(c.pins([file]))
    assert sha(file)==seal["sig"]["files"][str(file.relative_to(ROOT))]
    weights,meta=t.credits(z,idx,teacher,texts,policy)
    assert all(info[tag]==v for tag,v in meta.items())
    assert info["n"]==len(idx) and info["full_order"]==hx(idx) and info["unique"]==4*len(idx)
    cost=body["cost"]
    assert cost==info["cost"] and body["padded"]==seal["bill"]["padded"]
    assert cost["mass"]==info["keys_accepted"] and cost["nonzero"]==sum(sum(bool(v) for v in w) for w in weights)
    for tag in ("tests","n","physical","answers","full_order","unique"):
        assert fixed.setdefault(tag,info[tag])==info[tag]
    for tag in ("padded","initial"):
        assert fixed.setdefault(tag,body[tag])==body[tag]
    for tag in ("n","inp","out","mass","steps"):
        assert fixed.setdefault("cost_"+tag,cost[tag])==cost[tag]
    for tag in ("retained","step_mass","labels","skipped","all_keys","rank","eligible"):
        assert fixed.setdefault(tag,info[tag])==info[tag]
    if policy!="Loose":
        for tag in ("hist","prior","literal","canonical"):
            assert coordinated.setdefault(tag,info[tag])==info[tag]
    assert np.allclose([sum(map(sum,weights[j:j+4])) for j in range(0,len(idx),4) if j//4 not in info["skipped"]],info["step_mass"])
    return prior.observations(k,data,body,path),dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=body["steps"],train=body["train"],
      seconds=body["seconds"],cost=cost,adapter=sha(folder/"adapter.safetensors"),**meta)
def combinations(tab):
    vals=dict(tab)
    x=tab["Match"];y=tab["Cross"]
    vals["Mean"]={k:(v+y[k])/2 for k,v in x.items()}
    pairs=[("Match","Cross")]
    for a in tab:
        if a in ("Match","Cross"):continue
        pairs.extend((a,k) for k in ("Mean","Cross","Match"))
        if "Mix" in tab and a!="Mix":pairs.append((a,"Mix"))
    for a,b0 in pairs:vals[a+"-"+b0]={k:v-vals[b0][k] for k,v in vals[a].items()}
    for n in ("1","4","16"):
        if "M"+n in tab and "C"+n in tab:
            avg={k:(v+tab["C"+n][k])/2 for k,v in tab["M"+n].items()}
            vals["Both"+n]=avg
            vals["Both"+n+"-Mean"]={k:v-vals["Mean"][k] for k,v in avg.items()}
    return vals
def main(tag,k,mm,aa="Match,Cross,Mix"):
    models,arms=[x.split(",") for x in (mm,aa)]
    assert all(len(o)==len(set(o))>0 for o in (models,arms))
    assert set(arms)<=set(t.POLICIES)|{"Full"} and {"Match","Cross"}<=set(arms)
    z,lock=base.lock(rule.DOMAIN[k])
    ids,data=prior.source(k)
    src={**b.pins(),**c.pins([HERE,t.HERE,t.DOC,lock,prior.HERE,earlier.HERE,full.HERE,full.DOC,base.HERE,
                          mat.HERE,rule.HERE,mat.doc(z["domain"]),Path(geo.__file__)])}
    audits={};bins={}
    for m in models:
        tables={};checks={};fixed={};paired={}
        for a in arms:
            tables[a],checks[a]=audit(k,z,m,a,data,src,fixed,paired)
        assert checks["Match"]["agreement"]-checks["Cross"]["agreement"]==2*fixed["eligible"]
        audits[m]=dict(fixed=fixed,paired=paired,arms=checks)
        for a,vals in combinations(tables).items():bins.setdefault(a,[]).append(vals)
        print(k,m,[(a,round(100*tables[a]["primary"].mean(),3)) for a in arms],flush=True)
    report={a:p.batch(ids,np.ones(len(ids),bool),p.combine(vals),seed=11022026) for a,vals in bins.items()}
    st.export(st.RESULTS/"1102"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,task=k,
              teacher=t.TEACHER[k],students=models,arms=arms,report=report,audits=audits))
if __name__=="__main__":main(*sys.argv[1:])
