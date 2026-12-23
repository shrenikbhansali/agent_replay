"""Contrast within-step choices on a fixed list of dialogue interventions and services."""
import sys,os,sqlite3
from pathlib import Path
import numpy as np
import steps1132 as w
from steps1132 import c,read,q,sha,hx,ROOT,S,st
import reportfixed1123 as prior
import cxpanel as p
HERE=Path(__file__).resolve()
KEYS=("otherX","other_goldX","X","validX","legal_error","alignedX","parsedX","methodX","valuesX","keysX")
def values(grades):
    v={k:np.asarray(x,float) for k,x in grades.items() if k.endswith("X")}
    v["legal_error"]=v["validX"]-v["X"]
    assert all(t.shape==(730,) and np.isin(t,[0,1]).all() for t in v.values())
    assert np.all(v["otherX"]+v["validX"]<=1) and np.all(v["other_goldX"]<=v["otherX"])
    return np.stack([v[k] for k in KEYS])
def masks(data,i):
    x=data["wave1"][i]
    same=np.array([t["action"]==x["action"] for t in data["dev_eval"]])
    service=np.array([t["service"]==x["service"] for t in data["dev_eval"]])
    assert np.all(same<=service) and service.any()
    return np.stack([np.ones_like(same),~same,~service]),x["service"]
def positions(b):
    a=[t["dialogue"] for t in b["dev_eval"]]
    assert len(a)==730 and len(set(a))==320
    return a
def original(tag,mm,variants):
    models=mm.split(",");arms=variants.split(",")
    assert arms in [["Large"],["Large","Small"]] and len(set(models))==len(models)
    pins=c.pins([HERE,w.HERE,w.LOCK,w.DOC,prior.HERE,Path(p.__file__),Path(st.__file__)])
    tables={};info={};selection=read(w.single.LOCK)["plan"]["selected"]
    for m in models:
        rows,record,mask=prior.load(m,arms,pins)
        v,_=w.fixed.context(m,S,"FixedAgree");b=v[1][0];groups=positions(b)
        for a in arms:
            keep,service=masks(b,selection[a])
            assert keep[1].tolist()==[not x for x in mask[a]]
            x=rows["Agree"];y=rows[a]
            info.setdefault(a,dict(service=service,turn=selection[a],method=int((~keep[1]).sum()),
                   all_service=int((~keep[2]).sum())))
            assert info[a]["service"]==service
            for key,sub in (("all",keep[0]),("other_method",keep[1]),("other_service",keep[2]),("same_service",~keep[2])):
                t=tables.setdefault(a,{}).setdefault(key,[sub,[]])
                assert np.array_equal(t[0],sub)
                t[1].append({k:y[k]-x[k] for k in KEYS})
    result={a:{k:p.batch(groups,mask,p.combine(vs),seed=11322026) for k,(mask,vs) in u.items()} for a,u in tables.items()}
    st.export(c.P/"1132"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],students=models,pins=pins,
               report=result,operations=info))
def collect(m,pins):
    ctx=w.context(m,S);v,body,z,control,sig=ctx
    pins.update(sig["files"])
    tk=q.r.CachedSize(c.get_tokenizer(m))
    data=v[1][0];groups=positions(data)
    out=[];checks={};controls=values(body["grades"]);include=[];services=[]
    for a,step in w.design().items():
        u=st.check(1132,m,S,a,pins)
        pr=read(c.dest(1132,m,S,a)/"checked.json")
        path=c.folder(1132,m,S,a,pr["gpu"]);seal=read(path/"sealed.json")
        assert pr["sealed"]==sha(path/"sealed.json") and seal["job"]==pr["gpu"]
        assert seal["sig"]==dict(sig,arm=a,choice=step) and seal["hashes"]==w.single.assets(path)
        assert u["training"]==hx(seal["training"]) and u["details"]==seal["meta"]
        rows,ref,tests,meta=w.prepare(tk,v,z,step)
        assert meta==u["details"] and w.checkbill(rows,meta,z,seal["training"])
        raw=read(path/"generations.json");pair=[];limits=[];names=[]
        for label in w.LABELS:
            obs=w.evaluate(tk,v,body,control,raw[label],tests)
            assert obs==u["grades"][label]
            pair.append(values(obs));keep,name=masks(data,step[label])
            limits.append(keep);names.append(name)
        out.append(pair);include.append(limits);services.append(names)
        pins.update(c.pins([path/"sealed.json"]));pins.update(seal["hashes"])
        checks[a]=dict(cpu=pr["cpu"],gpu=pr["gpu"],seconds=u["seconds"],control=sig["control"],device=sig["device"])
        print("checked",m,a,flush=True)
    return np.stack(out),np.stack(include),services,groups,controls,checks
def distribution(groups,y,mask):
    # y [model,step,metric,row]. Use one joint dialogue draw across every step-specific denominator.
    nf,ns,nk,nr=y.shape
    assert mask.shape==(ns,nr) and nk==len(KEYS)
    design=st.Paired(groups,np.ones(nr,bool),seed=11322026)
    counts=mask@design.group
    histories=y*mask[None,:,None,:]
    points=100*histories.sum(-1)/mask.sum(-1)[None,:,None]
    totals=histories.mean(0)@design.group
    den=counts@design.w.T
    assert (den>0).all()
    draw=100*(totals@design.w.T)/den[:,None,:]
    low,high=np.quantile(draw.mean(0),[.025,.975],axis=1)
    effect=points.mean((0,1))
    return {k:dict(mean=round(float(effect[j]),6),by_fit=st.rounded(points[:,:,j].mean(1)),
             step=st.rounded(points[:,:,j].mean(0)),individual=st.rounded(points[:,:,j]),
             lo=round(float(low[j]),6),hi=round(float(high[j]),6)) for j,k in enumerate(KEYS)}
def analyze(groups,studies,controls,include):
    assert studies.shape==(3,14,2,len(KEYS),730) and controls.shape==(3,len(KEYS),730)
    high,low=studies[:,:,0],studies[:,:,1];a=controls[:,None]
    choices=np.stack((a-high,a-low),axis=2).reshape(3,28,len(KEYS),730)
    tables={}
    for j,part in enumerate(("all","other_method","other_service")):
        ok=include[:,:,j]
        pairs=ok[:,0]&ok[:,1];mask=ok.reshape(28,730)
        tab={"Small-Large":distribution(groups,low-high,pairs),
             "Agree-Large":distribution(groups,a-high,ok[:,0]),
             "Agree-Small":distribution(groups,a-low,ok[:,1]),
             "Agree-changes":distribution(groups,choices,mask)}
        tables[part]=tab
    x=tables["all"]["Small-Large"]["otherX"]
    vals=np.asarray(tables["all"]["Agree-changes"]["otherX"]["step"])
    constraints=dict(greater=bool(x["mean"]>=5),positive=int(np.sum(np.asarray(x["step"])>0)),
        typical=int(np.sum(vals>=10)),range=st.rounded(np.quantile(vals,[0,.1,.5,.9,1])),
        early=round(float(vals[:14].mean()),6),late=round(float(vals[14:].mean()),6))
    return tables,constraints
def main(tag):
    pins=c.pins([HERE,w.HERE,w.LOCK,w.DOC,Path(st.__file__)])
    allrows=[];control=[];checks={};common={}
    for m in w.TRIO:
        rows,ok,services,groups,ref,ck=collect(m,pins)
        for key,v in (("groups",groups),("mask",ok.tolist()),("names",services)):
            assert common.setdefault(key,hx(v))==hx(v)
        allrows.append(rows);control.append(ref);checks[m]=ck
    out,criteria=analyze(groups,np.stack(allrows),np.stack(control),ok)
    st.export(c.P/"1132"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=w.TRIO,report=out,
           criteria=criteria,steps=w.STEPS,selection=w.design(),checks=checks,services=services,counts=ok.sum(-1).tolist()))
def test():
    groups=["d"+str(i%320) for i in range(730)]
    gen=np.random.default_rng(1132)
    sample=gen.random((3,14,2,len(KEYS),730));control=gen.random((3,len(KEYS),730))
    mask=gen.random((14,2,3,730))>.08;mask[:,:,0]=True
    out,z=analyze(groups,sample,control,mask)
    for j,k in enumerate(KEYS):
        v=out["all"]["Small-Large"][k]
        y=(sample[:,:,1,j]-sample[:,:,0,j]).mean(1)
        ref=st.Paired(groups,seed=11322026)(y)
        for field in ("lo","hi","mean","by_fit"):assert np.allclose(ref[field],v[field],atol=1e-5)
        a=np.mean([100*(sample[:,j0,1,j]-sample[:,j0,0,j])[:,mask[j0,:,2].all(0)].mean() for j0 in range(14)])
        assert abs(a-out["other_service"]["Small-Large"][k]["mean"])<1e-5
    print("passed",flush=True)
if __name__=="__main__":{"main":main,"original":original,"test":test}[sys.argv[1]](*sys.argv[2:])
