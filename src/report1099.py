"""Contrast matched histories with full approvals, separating predictive rankings from causal exchanges."""
import sys,os,sqlite3
from pathlib import Path
import numpy as np
import all1099 as train
import report1094 as prior
from report1094 import fit,w,b,p,st,rule,geo,mat,c,MODELS,read,sha,hx,ROOT
HERE=Path(__file__).resolve()
def order(k,z,s,data):
    ix=train.population(z,data[0] if k=="S" else None)
    keys=z["design"]["keys"]
    return sorted(ix,key=lambda i:hx(["1093 training" if k=="S" else str(z["domain"])+" order",s,keys[i]]))
def audit(k,z,m,teacher,policy,data,src,fixed,pairs):
    study=1099;s=rule.SEEDS[z["domain"]];a=k+"_"+teacher+"_"+policy
    if k=="S":body=b.load(study,m,s,a,src,train)
    elif k=="G":body=geo.load(study,m,s,a,src)
    else:body=st.check(study,m,s,a,src)
    proof=read(c.dest(study,m,s,a)/"checked.json")
    f=c.folder(study,m,s,a,proof["gpu"])
    path=f/("executed_"+proof["cpu"]+".json")
    log=f/"sealed.json";seal=read(log)
    assert proof["sealed"]==sha(log) and seal["job"]==proof["gpu"]
    assert seal["hashes"]==train.assets(f)
    src.update(c.pins([log]));src.update(seal["hashes"])
    assert (body["model"],body["seed"],body["arm"])==(m,s,a)
    sig=seal["sig"]
    assert sig["arm"]==a and sig["job_lock"]==z["job"] and sig["study"]==z["domain"]
    for file in (train.HERE,train.DOC,fit.HERE,rule.HERE,mat.HERE,mat.doc(z["domain"])):
        assert sig["files"][str(file.relative_to(ROOT))]==sha(file)
    assert sig["files"]["results/program/"+str(z["domain"])+"/locked.json"]==fit.LOCK[z["domain"]]
    idx=order(k,z,s,data)
    weights,meta=train.allocate(z,idx,teacher,policy)
    info=body["details"]
    assert all(info[col]==v for col,v in meta.items()) and info["full_order"]==hx(idx)
    assert body["initial"]==seal["initial"] and seal["details"]==info and body["steps"]==seal["steps"]
    assert info["n"]==len(idx) and info["unique"]==len(idx)*4
    assert info["cost"]==body["cost"] and body["padded"]==seal["bill"]["padded"]
    assert info["cost"]["nonzero"]==info["cost"]["mass"]==info["original"]
    assert info["mass"]==[sum(map(sum,weights[i:i+4])) for i in range(0,len(idx),4) if i//4 not in info["skipped"]]
    for key in ("full_order","physical","answers","tests","n","unique"):
        assert fixed.setdefault(key,info[key])==info[key]
    assert fixed.setdefault("initial",body["initial"])==body["initial"]
    common=pairs.setdefault(teacher,{})
    for key in ("original","source","skipped","cost","hist","targets","labels","mass"):
        assert common.setdefault(key,info[key])==info[key]
    assert common.setdefault("padded",body["padded"])==body["padded"]
    values=prior.observations(k,data,body,path)
    return values,dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=body["steps"],seconds=body["seconds"],train=body["train"],
           adapter=sha(f/"adapter.safetensors"),**meta)
def main(tag,k,mm,tt="",extras=""):
    students=mm.split(",");teachers=tt.split(",") if tt else list(MODELS)
    for v in (students,teachers):assert v and len(set(v))==len(v) and set(v)<=set(MODELS)
    more=[] if not extras else extras.split(",")
    assert all(a.split("_")[0] in teachers and a.split("_")[1] in train.POLICIES[1:] for a in more)
    assert len(more)==len(set(more))
    z,lock=fit.lock(rule.DOMAIN[k])
    groups,data=prior.source(k)
    study=z["domain"]
    src={**b.pins(),**c.pins([lock,HERE,train.HERE,train.DOC,prior.HERE,fit.HERE,mat.HERE,rule.HERE,mat.doc(study),
                        prior.color.HERE,Path(geo.__file__)])}
    plan=z["groups"][z["task"]];counts=plan["frequencies"]
    rates=[counts[m]["match"]/(counts[m]["match"]+counts[m]["cross"]) for m in teachers]
    bins={};records={};contrasts=[(a,a.split("_")[0]) for a in more]
    if len(teachers)>1:
        top=teachers[int(np.argmax(rates))];low=teachers[int(np.argmin(rates))]
        contrasts.append((top,low))
        if {"olmo7","ms24"}<=set(teachers) and ("olmo7","ms24") not in contrasts:contrasts.append(("olmo7","ms24"))
    for m in students:
        fixed={};paired={};table={};arms={}
        for a in teachers+more:
            who,pol=(a,"Full") if a in teachers else a.split("_")
            table[a],arms[a]=audit(k,z,m,who,pol,data,src,fixed,paired)
            assert np.isclose(arms[a]["agree_before"]/arms[a]["original"],rates[teachers.index(who)])
        records[m]=dict(fixed=fixed,paired=paired,arms=arms)
        for x,y in contrasts:
            table[x+"-"+y]={key:t0-table[y][key] for key,t0 in table[x].items()}
        for a,v in table.items():bins.setdefault(a,[]).append(v)
        print(m,k,[(a,round(100*table[a]["primary"].mean(),2)) for a in teachers+more],flush=True)
    report={a:p.batch(groups,np.ones(len(groups),bool),p.combine(vals),seed=10992026) for a,vals in bins.items()}
    ranks={}
    if len(teachers)>1:
        for var in bins[teachers[0]][0]:
            if var not in ("primary","word_copy","test_success_all","word_success_all","C","AC","pixel_all","pixel_all16","X","all_XCD","alignedX","other_goldX"):continue
            ys=np.stack([[100*t0[var].mean() for t0 in bins[a]] for a in teachers],axis=1)
            ranks[var]=dict(scores=ys.tolist(),by_approval=prior.rank(rates,ys,teachers,students),
                common=prior.rank([counts[a]["agree"] for a in teachers],ys,teachers,students))
    st.export(st.RESULTS/"1099"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,domain=k,
           teachers=teachers,extra=more,students=students,agreement=rates,report=report,rankings=ranks,audits=records))
if __name__=="__main__":main(*sys.argv[1:])
