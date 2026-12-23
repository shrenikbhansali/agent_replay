"""Recover order preferences, successful retrieval contracts and paired call scores on native SGD."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import position1105 as t
import cxpanel as panels
from cxpanel import st
from position1105 import h,p,q,read,hx,c,ROOT,sha
HERE=Path(__file__).resolve()
def evidence(teacher,src):
    b,body,raw,extra=t.collector(teacher)
    src.update(extra)
    ck=c.dest(1104,teacher,t.SEED,h.ARM)/"checked.json"
    src.update(c.pins([ck,ck.with_name("summary.json")]))
    out=body["score"]["counts"].copy()
    out.update(seconds=body["seconds"],generated=body["generated"],inputs=body["info"]["tokens"])
    bits=np.asarray(body["score"]["bits"],int)
    hits=np.array(body["info"]["hits"],int)
    active=hits>=0;idx=np.flatnonzero(active)
    x=bits[idx,hits[idx]];y=bits[idx,1-hits[idx]]
    assert len(x)==581 and x.sum()==out["lead"] and y.sum()==out["trail"]
    labels=[u["dialogue"] for u in b["wave1"]]
    assert len(set(labels))==320
    ca=st.Paired(labels,seed=11042026)
    cc=st.Paired(labels,active,seed=11042026)
    v=np.zeros(len(labels),float);v[active]=x-y
    out["preference"]=cc(v)
    out["ranked"]=ca(bits[:,0]-bits[:,1])
    out.update(onlylead=int(x@(1-y)),onlytrail=int(y@(1-x)),both_covered=int(x@y))
    for pol in t.POLICIES:
        _,_,meta=t.design(b,body,raw,t.SEED,pol)
        out[pol]=meta
    return b,body,raw,out
def audit(m,s,teacher,start,policy,group,src,fixed,anchor):
    b,data,raw=group
    a="_".join([teacher,policy,start])
    z=st.check(1105,m,s,a,src)
    assert (z["model"],z["seed"],z["arm"])==(m,s,a)
    ck=read(c.dest(1105,m,s,a)/"checked.json")
    fold=c.folder(1105,m,s,a,ck["gpu"])
    log=fold/"sealed.json";seal=read(log)
    assert sha(log)==ck["sealed"] and seal["hashes"]==t.assets(fold)
    src.update(seal["hashes"]);src.update(c.pins([log]))
    assert seal["sig"]["arm"]==a and seal["sig"]["seed"]==s and seal["sig"]["model"]==m
    assert seal["job"]==ck["gpu"] and z["initial"]==seal["initial"] and z["padded"]==seal["bill"]["padded"]
    for file in (t.HERE,t.DOC,h.HERE,h.DOC):
        assert seal["sig"]["files"][str(file.relative_to(ROOT))]==sha(file)
    for key in ("padded","initial"):assert fixed.setdefault(key,z[key])==z[key]
    info=z["details"];assert info==seal["details"] and z["steps"]==seal["steps"]
    take,weights,design=t.design(b,data,raw,s,policy)
    assert all(info[k]==v for k,v in design.items())
    assert info["n"]==len(take)
    assert info["step_mass"]==[sum(map(sum,weights[j:j+4])) for j in range(0,len(take),4)]
    assert info["cost"]["nonzero"]==sum(v0>0 for u in weights for v0 in u)
    for k in ("physical","targets","tests","hist","keys","sequence","n","tokens"):
        assert fixed.setdefault(k,info[k])==info[k]
    if policy!="Full":
        base=anchor.setdefault("reference",info)
        t.paired(info,base,policy=="Soft" or base["policy"]=="Soft")
    doc,hits=h.plan(b,"dev_eval")
    assert z["hits"]==hits and z["docs"]==doc
    assert set(z["panels"])==set(t.PANELS)
    logged=read(fold/"generations.json")
    features={}
    for task,vals in z["panels"].items():
        assert hx(logged[task])==vals["outputs"]
        matrix={k:np.array(v,float) for k,v in vals["grades"].items()}
        roles=2 if task!="D" else 1
        assert all(x.shape==(730,roles) and np.isin(x,[0,1]).all() for x in matrix.values())
        assert np.all(matrix["exact"]+matrix["legal_error"]==matrix["valid"])
        nm=[[p0[0] for p0 in pair] for pair in vals["calls"]]
        assert np.array_equal(matrix["method"],[[float(k==x["action"]) for k in pair] for pair,x in zip(nm,b["dev_eval"],strict=True)])
        out={k:v.mean(1) for k,v in matrix.items()}
        if task!="D":
            args=np.arange(730)
            assert np.array_equal(matrix["lead"],[[float(op==b["archive"][doc[j][i]]["action"]) for i,op in enumerate(pair)] for j,pair in enumerate(nm)])
            assert np.array_equal(matrix["trail"],[[float(op==b["archive"][doc[j][1-i]]["action"]) for i,op in enumerate(pair)] for j,pair in enumerate(nm)])
            assert np.array_equal(matrix["chosen"],matrix["lead"]+matrix["trail"])
            for k in ("method","exact","valid","lead","trail"):
                arr=matrix[k]
                out[k+"_rank"]=arr[:,0]
                out[k+"_flip"]=arr[:,1]
                out[k+"_both"]=arr.prod(1)
                out[k+"_either"]=arr.max(1)
                if k in ("method","exact"):
                    field=np.maximum(0,np.array(hits))
                    out[k+"_if_first"]=arr[args,field]*(np.array(hits)>=0)
                    out[k+"_if_last"]=arr[args,1-field]*(np.array(hits)>=0)
                    out[k+"_gap"]=out[k+"_if_first"]-out[k+"_if_last"]
            out["method_change"]=np.array([float(x!=y) for x,y in nm])
            out["answer_change"]=np.array([float(x!=y) for x,y in vals["calls"]])
            out["advantage"]=out["lead"]-out["trail"]
            out["react"]=out["lead_both"]+out["trail_both"]
            assert np.all(out["method_change"]>=out["react"])
        features.update({task+"_"+k:v for k,v in out.items()})
    for feat in ("exact","method","lead","lead_both","react","exact_both","valid","legal_error"):
        features["menu_"+feat]=features["L_"+feat]-features["R_"+feat]
    return features,dict(gpu=ck["gpu"],cpu=ck["cpu"],steps=z["steps"],details=info,
        adapter=sha(fold/"adapter.safetensors"),seconds=z["seconds"],train=z["train"],padded=z["padded"])
def source():
    return c.pins([HERE,t.HERE,t.DOC,h.HERE,h.DOC,Path(st.__file__),Path(panels.__file__)])
def teachers(tag,mm):
    src=source();measured={}
    for m in mm.split(","):
        measured[m]=evidence(m,src)[-1]
        print(m,measured[m]["eligible"],measured[m]["preference"],flush=True)
    st.export(st.RESULTS/"1104"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,teachers=measured))
def analyze(tag,mm,teacher="gr8",aa="Lead,Trail,Random,Rank",start="Cold",seeds=t.SEED):
    src=source()
    *group,collector=evidence(teacher,src)
    b,data,raw=group
    xs=b["dev_eval"];docs,hits=h.plan(b,"dev_eval")
    cover=np.array(hits)>=0
    assert cover.sum()==590
    masks=panels.masks(xs)
    masks.update(covered=cover,uncovered=~cover,ranked=np.array(hits)==0,second=np.array(hits)==1)
    masks["same_service"]=np.asarray([b["archive"][i]["service"]==b["archive"][j]["service"] for i,j in docs])
    assert masks["same_service"].sum()==315
    models=mm.split(",");how=aa.split(",");ss=seeds.split(",")
    assert all(len(set(x))==len(x)>0 for x in (models,how,ss))
    assert {"Lead","Trail"}<=set(how)
    reports={};records={};fits=[]
    for m,s in itertools.product(models,ss):
        vals={};audit0={};fixed={};anchor={}
        for policy in how:
            vals[policy],audit0[policy]=audit(m,s,teacher,start,policy,group,src,fixed,anchor)
        records[m+"_"+s]=dict(shared=fixed,arms=audit0)
        fits.append([m,s])
        assert audit0["Lead"]["details"]["positions"]["lead"]-audit0["Trail"]["details"]["positions"]["lead"]==collector["eligible"]
        vals["Mean"]={k:(v0+vals["Trail"][k])/2 for k,v0 in vals["Lead"].items()}
        for x,y in (("Lead","Trail"),("Random","Mean"),("Random","Rank"),("Rank","Inverse"),
                ("Random","Lead"),("Random","Trail"),("Soft","Random"),("Rank","Mean"),("Full","Rank"),
                ("Lead","Rank"),("Trail","Rank"),("Full","Random"),("Soft","Mean")):
            if x in vals and y in vals:vals[x+"-"+y]={key:v0-vals[y][key] for key,v0 in vals[x].items()}
        for k,row in vals.items():reports.setdefault(k,[]).append(row)
        print(m,s,[round(vals[k]["R_lead"].mean(),4) for k in how],flush=True)
    part=[prefix+"_"+v for prefix in ("R","L") for v in ("lead","trail","method","method_both","exact","exact_both",
        "react","lead_both","trail_both","method_change","exact_rank","exact_flip","exact_if_first","exact_if_last","exact_gap",
        "method_if_first","method_if_last","legal_error","chosen","valid","parsed_lead")]+["D_exact","D_method"]
    result={k:panels.all_panels(xs,panels.combine(tabs),filters=masks,seed=11052026,subset=part)
        for k,tabs in reports.items()}
    st.export(st.RESULTS/"1105"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,teacher=teacher,
        collector=collector,fits=fits,start=start,policies=how,report=result,audits=records))
if __name__=="__main__":{"collect":teachers,"analyze":analyze}[sys.argv[1]](*sys.argv[2:])
