"""Four placement schedules for the same four exchanges, with schedule-specific baselines."""
import sys,os,sqlite3
from pathlib import Path
import numpy as np
import placement1109 as fit
import report1107 as ref
import cxstats as st
from report1107 import c,read,hx,sha,ROOT,SEED,metric,FIELDS,delta
HERE=Path(__file__).resolve()
def obtain(m,a,src,fixed,blocks,units,sig0):
    s=SEED
    body=st.check(1109,m,s,a,src)
    assert (m,s,a)==(body["model"],body["seed"],body["arm"])
    pr=read(c.dest(1109,m,s,a)/"checked.json")
    out=c.folder(1109,m,s,a,pr["gpu"])
    seal=read(out/"sealed.json")
    assert pr["sealed"]==sha(out/"sealed.json") and seal["job"]==pr["gpu"]
    assert seal["sig"]==sig0
    assert seal["hashes"]==fit.assets(out)
    for k,v in dict(common=body["checks"],initial=body["initial"],padded=body["padded"]).items():
        assert fixed.setdefault(k,v)==v
    assert body["checks"]==seal["checks"] and body["initial"]==seal["initial"]
    path=out/("executed_"+pr["cpu"]+".json")
    assert c.pins([path])==pr["executed"]==body["executed"]
    receipts=read(path)
    assert set(receipts)=={v for t in body["fits"] for v in t["panel"]["transactions"] if v}
    assert body["calls"]==len(receipts)
    src.update(seal["hashes"]);src.update(c.pins([out/"sealed.json",path]))
    raw=read(out/"generations.json")
    records=[]
    for i,row,u,y in zip(blocks[a],body["fits"],seal["fits"],raw,strict=True):
        assert row["case"]==units[i] and all(v==u[k] for k,v in row.items() if k!="panel")
        panel=row["panel"]
        assert row["outputs"]==panel["outputs"]==hx(y) and len(y)==1600
        assert u["bill"]["padded"]==body["padded"]
        for k,v in body["checks"]["cost"].items():assert u["bill"][k]==v
        assert (row["steps"]==body["checks"]["base"])==(i==-1)
        keys=panel["transactions"]
        for f,arr in (("valid",[bool(x) for x in keys]),("nonempty",[bool(x and receipts[x]["foreground"]) for x in keys])):
            assert arr==np.asarray(panel["grades"][f]).ravel().tolist()
        records.append(dict(case=row["case"],job=pr["gpu"],metrics=metric(panel),
            steps=row["steps"],outputs=row["outputs"],trained=row["trained"],losses=hx(u["bill"]["loss"])))
    return records
def project(a):
    assert a.shape==(4,4)
    mu=a.mean()
    # Cyclic schedule j places request j+k in column k.
    byquestion=np.array([[a[j,(i-j)%4] for j in range(4)] for i in range(4)]).mean(1)
    byplace=a.mean(0);byorder=a.mean(1)
    r=np.array([[a[j,k]-byplace[k]-byorder[j]-byquestion[(j+k)%4]+2*mu for k in range(4)] for j in range(4)])
    v=dict(item=np.var(byquestion),place=np.var(byplace),rotation=np.var(byorder),residual=np.mean(r*r))
    assert np.isclose(sum(v.values()),a.var(),atol=1.e-10)
    return dict(mean=float(mu),sd=float(a.std()),low=float(a.min()),high=float(a.max()),matrix=a.tolist(),
                item=byquestion.tolist(),step=byplace.tolist(),rotation=byorder.tolist(),
                effect=float(byplace[1]-byplace[3]),shares={k:float(x/a.var()) if a.var()>1e-10 else 0. for k,x in v.items()})
def analyze(m,src):
    digests=set();same={};fixed={};allrows={};scores={k:[] for k in FIELDS}
    for j in range(4):
        a="R"+str(j)
        z,data,w,sig,texts,units=fit.context(m,SEED,a)
        src.update(sig["files"])
        check={};records=obtain(m,a,src,check,{a:sig["block"]},units,sig)
        assert len(records)==5
        for key in ("cost","inputs","original","literal"):
            val=check["common"][key];assert fixed.setdefault(key,val)==val
        assert fixed.setdefault("initial",check["initial"])==check["initial"]
        control=records[0];assert control["case"]["index"]==-1
        for k,v in enumerate(records):
            if k:
                assert v["case"]["placed"]==fit.TIMES[k-1] and v["case"]["index"]==fit.ITEMS[(k-1+j)%4]
            assert v["steps"] not in digests;digests.add(v["steps"])
        proof=read(c.dest(1109,m,SEED,a)/"checked.json")
        seal=read(c.folder(1109,m,SEED,a,proof["gpu"])/"sealed.json")
        for v in seal["fits"]:
            i=v["case"]["index"]
            assert same.setdefault(i,v["unrotated"])==v["unrotated"]
            if j==0:assert v["steps"]==v["unrotated"]
        if j==0:
            original=st.check(1107,m,SEED,"P00",src)
            assert original["checks"]["base"]==control["steps"] and original["initial"]==check["initial"]
            for v,r in zip((control,records[2]),original["fits"][:2],strict=True):
                assert v["case"]["index"]==r["case"]["index"] and v["steps"]==r["steps"]
                v["compared"]={key:v[key]==r[key] for key in ("trained","outputs")}
        for f in FIELDS:scores[f].append([delta(control,v)[f] for v in records[1:]])
        allrows[a]=records
    assert len(digests)==20 and len(same)==5
    return dict(rows=allrows,common=fixed,metrics={k:project(np.array(v)) for k,v in scores.items()})
def pre():
    for name in ("item","place","rotation"):
        a=np.array([[dict(place=i,item=(j+i)%4,rotation=j)[name] for i in range(4)] for j in range(4)])
        assert project(a)["shares"][name]==1.
    print("passed")
def main(tag,mm):
    pre()
    lock=st.RESULTS/"1108/all.json";src=c.pins([HERE,ref.HERE,fit.HERE,fit.DOC,lock,Path(ref.maps.__file__),Path(st.__file__)])
    models=mm.split(",")
    assert all(m in read(lock)["values"] for m in models) and len(set(models))==len(models)
    res={m:analyze(m,src) for m in models};summary={}
    for k in FIELDS:
        vals=[y["metrics"][k] for y in res.values()]
        summary[k]=dict(overall=project(np.mean([y["matrix"] for y in vals],axis=0)),
              by_fit=[y["effect"] for y in vals],
              mean_shares={j:float(np.mean([y["shares"][j] for y in vals])) for j in ("item","place","rotation","residual")})
    st.export(c.P/"1109"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,students=models,
       times=fit.TIMES,items=fit.ITEMS,results=res,summary=summary))
if __name__=="__main__":{"pre":pre,"main":main}[sys.argv[1]](*sys.argv[2:])
