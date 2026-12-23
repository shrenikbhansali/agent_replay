"""Compare exact repeats, then analyze fixed populations of 1107 exchanges and locked 1108 predictions."""
import sys,os,sqlite3,hashlib
from pathlib import Path
import numpy as np
import census1107 as fit
import forecast1108 as local
import report1066 as maps
import cxstats as st
from census1107 import c,read,sha,ROOT,hx,SEED
HERE=Path(__file__).resolve()
FIELDS=("copy_X","pixel_X","pixel_M","pixel_all","valid","valid_X","other_pixel_X","wrong_nonempty_X","blank_X","display_X","geo_X","exact_all")
def digest(file):
    from safetensors.torch import load_file
    import torch
    h=hashlib.sha256();state=load_file(str(file),device="cpu")
    assert state
    for k,v in sorted(state.items()):
        h.update(repr((k,tuple(v.shape),str(v.dtype))).encode())
        h.update(v.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def metric(panel):
    val=maps.features(panel,"Dual")
    return {k:round(float(val[k].mean()*100.),6) for k in FIELDS}
def orig(m,i,checks,src):
    study,a=(1095,"G_olmo7") if i==-1 else (1106,"G_One")
    z=maps.load(study,m,SEED,a,src)
    pr=read(c.dest(study,m,SEED,a)/"checked.json")
    folder=c.folder(study,m,SEED,a,pr["gpu"])
    seal=read(folder/"sealed.json")
    assert z["steps"]==seal["steps"] and z["details"]==seal["details"]
    assert checks["initial"]==z["initial"]==seal["initial"] and z["padded"]==checks["padded"]
    assert z["cost"]==checks["common"]["cost"] and z["details"]["tests"]["Dual"]==checks["common"]["inputs"]
    for k in ("full_order","hist","targets","physical","answers"):
        assert z["details"][k]==checks["common"][k]
    tab=z["panels"]["Dual"]
    src.update(seal["hashes"]);src.update(seal["sig"]["files"])
    return dict(job=pr["gpu"],metrics=metric(tab),outputs=tab["outputs"],steps=z["steps"],
                trained=digest(folder/"adapter.safetensors"),losses=hx(seal["bill"]["loss"]))
def obtain(m,a,src,fixed,blocks,units,sig0):
    s=SEED
    body=st.check(1107,m,s,a,src)
    assert (m,s,a)==(body["model"],body["seed"],body["arm"])
    pr=read(c.dest(1107,m,s,a)/"checked.json")
    out=c.folder(1107,m,s,a,pr["gpu"])
    seal=read(out/"sealed.json")
    assert pr["sealed"]==sha(out/"sealed.json") and seal["job"]==pr["gpu"]
    assert seal["sig"]==dict(sig0,arm=a,block=blocks[a])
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
def stats(vals):
    z=np.asarray(vals,float)
    assert z.ndim==1 and len(z)>0
    return dict(n=len(z),mean=float(z.mean()),min=float(z.min()),max=float(z.max()),
                sd=float(z.std()),p10=float(np.quantile(z,.1)),median=float(np.median(z)),p90=float(np.quantile(z,.9)),
                up10=int((z>=10.-1e-8).sum()),down10=int((z<=-10.+1e-8).sum()))
def delta(base,row):
    return {k:round((row["metrics"][k]-base["metrics"][k])*(-1 if k=="copy_X" else 1),6) for k in FIELDS}
def summarize(base,rows):
    return {k:stats([delta(base,y)[k] for y in rows]) for k in FIELDS}
def rank(y,forecasts,steps,ix,within):
    y=np.asarray(y,float)
    i,j=np.triu_indices(len(y),1)
    if within:
        eq=np.asarray(steps)[i]==np.asarray(steps)[j]
        i,j=i[eq],j[eq]
    assert len(i)>0
    sign=np.sign(y[i]-y[j]);tied=int((sign==0).sum())
    scores={}
    for name in forecasts[0]:
        x=np.asarray([v[name] for v in forecasts])
        vals=np.sign(x[i]-x[j])*sign
        win=int((vals>0).sum());tie=int((vals==0).sum())
        pick=min(range(len(x)),key=lambda k:(-x[k],ix[k]))
        scores[name]=dict(n=len(i),wins=win,ties=tie,losses=len(i)-win-tie,
             concordance=(win+.5*tie)/len(i),untied=(win+.5*(tie-tied))/(len(i)-tied) if tied<len(i) else None,
             index=ix[pick],score=float(y[pick]),regret=float(y.max()-y[pick]))
    return dict(n=len(i),ties=tied,ceiling=1.-.5*tied/len(i),scores=scores,uniform=float(y.mean()),
                best=float(y.max()),lowest=float(y.min()))
def forecast(base,records,pred,within):
    ix=[r["case"]["index"] for r in records]
    steps=[r["case"]["step"] for r in records]
    assert 107 not in ix and len(set(ix))==len(ix)
    assert pred["initial"] and pred["design"]["checks"]["base"]==base["steps"]
    check=dict(pred["design"]["pairs"])
    assert all(check[i]==j-1 for i,j in zip(ix,steps))
    x=[pred["coef"][str(i)] for i in ix]
    out={}
    for k in ("pixel_all","copy_X","pixel_X"):
        y=[delta(base,r)[k] for r in records] if k=="copy_X" else [r["metrics"][k] for r in records]
        out[k]=dict(all=rank(y,x,steps,ix,False))
        if within:out[k]["within"]=rank(y,x,steps,ix,True)
    return out
def analyze(m,mode,src,pred):
    z,data,w,sig,texts,units=fit.context(m,SEED,"P00")
    src.update(sig["files"])
    blocks,_=fit.frame(z,data,SEED)
    fixed={}
    duplicate=obtain(m,"P00",src,fixed,blocks,units,sig)
    ref=orig(m,-1,fixed,src);ex=orig(m,107,fixed,src)
    repeats={}
    for control,obs,p in [(ref,duplicate[::2],"Min"),(ex,duplicate[1::2],"One")]:
        vals=[control]+obs
        assert len(set(v["steps"] for v in vals))==1
        repeats[p]=dict(runs=vals,unique={k:len(set(v[k] for v in vals)) for k in ("trained","losses","outputs")},
                        spread={k:np.ptp([v["metrics"][k] for v in vals]).item() for k in FIELDS})
    print(m,[(k,v["unique"],v["spread"]["pixel_all"],v["spread"]["copy_X"]) for k,v in repeats.items()],flush=True)
    result=dict(checks=fixed,repeats=repeats,change107=delta(ref,ex))
    if mode=="repeat":return result
    assert pred["initial"]==fixed["initial"] and pred["design"]["checks"]==fixed["common"]
    records=[]
    for j in range(1,39 if mode=="census" else 5):
        records.extend(obtain(m,"P%02d"%j,src,fixed,blocks,units,sig))
    assert len(records)==len(set(v["steps"] for v in records))==(228 if mode=="census" else 24)
    for r in records:
        assert r["steps"] not in (ref["steps"],ex["steps"])
        r["change"]=delta(ref,r)
    result.update(records=records,sample=summarize(ref,records[:24]),sampleForecast=forecast(ref,records[:24],pred,False),
           restored=pred["trained"]==ref["trained"],max_abs=pred["max_abs"])
    if mode=="census":
        assert set(v["case"]["index"] for v in records)==set(units)-{-1,107}
        result.update(census=summarize(ref,records),including=summarize(ref,records+[ex]),
                forecast=forecast(ref,records,pred,True),
                by_edit={e:summarize(ref,[r for r in records if r["case"]["edit"]==e]) for e in fit.geo.d.EDITS},
                rank107={k:[1+sum(v["change"][k]>result["change107"][k] for v in records),
                            1+sum(v["change"][k]>=result["change107"][k] for v in records)] for k in FIELDS})
    return result
def main(tag,mm,mode="repeat",lock=""):
    assert mode in ("repeat","sample","census") and (mode=="repeat")== (not lock)
    src=c.pins([HERE,fit.HERE,fit.DOC,local.HERE,local.DOC,Path(st.__file__),Path(maps.__file__)])
    preds={}
    if lock:
        path=c.P/"1108"/(lock+".json")
        src.update(c.pins([path]));z=read(path)
        assert all(sha(ROOT/p)==v for p,v in z["pins"].items())
        src.update(z["pins"]);preds=z["values"]
    models=mm.split(",")
    assert len(set(models))==len(models)
    rows={m:analyze(m,mode,src,preds[m] if lock else None) for m in models}
    st.export(c.P/"1107"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,models=models,
             predictions=lock,mode=mode,results=rows))
if __name__=="__main__":main(*sys.argv[1:])
