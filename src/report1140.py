"""Sparse paragraph reordering with all semantic and protocol relations fixed."""
import sys,os,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import twosent1140 as f
import report1121 as r
from report1121 import c,l,st,q,t,origin,read,hx,sha,ROOT,SEED,receipt,ORDERS,features,b,p
HERE=Path(__file__).resolve()
def load(m,arm,bank0,tests,meta,pointers,pins,fixed):
    task,ref,proof,sig=f.context(m,SEED,arm)
    rows,details=f.assign(bank0,sig)
    details.update(tests=meta,eval=hx(tests),ptr=hx(pointers))
    body=st.check(1140,m,SEED,arm,pins)
    pr=read(c.dest(1140,m,SEED,arm)/"checked.json")
    out=c.folder(1140,m,SEED,arm,pr["gpu"])
    seal=read(out/"sealed.json");log=out/("executed_"+pr["cpu"]+".json")
    assert pr["sealed"]==sha(out/"sealed.json") and seal["hashes"]==origin.base.assets(out)
    assert pr["registration"]==c.pins([receipt.HERE,receipt.DOC])
    assert pr["gpu"]==seal["job"] and seal["sig"]==sig
    assert sig["device"]==read(out/"environment.json")["device"] and seal["initial"]==sig["initial"]
    assert pr["executed"]==body["executed"]==c.pins([log])
    pins.update(pr["registration"]);pins.update(c.pins([out/"sealed.json",log]))
    pins.update(seal["hashes"]);pins.update(seal["sig"]["files"])
    assert seal["details"]==body["details"]==details
    assert seal["steps"]==body["steps"]==hx(rows)
    assert seal["initial"]==body["initial"] and seal["trained"]==body["trained"]
    l.checkbill(seal["bill"],rows)
    hist=[]
    for step in rows:
        freq=Counter()
        for key,x,y,w in step:
            if w:freq.update(x)
        hist.append(sorted(freq.items()))
    shared=dict(hist=hx(hist),initial=body["initial"],padded=body["padded"],cost=details["cost"],
         fixed=details["fixed"],tests=details["eval"])
    for k,v in shared.items():assert fixed.setdefault(k,v)==v
    assert seal["bill"]["padded"]==body["padded"]
    assert read(out/"pointers.json")==pointers
    raw=read(out/"predictions.json")
    tx=read(log)
    assert set(tx)=={v for tab in body["panels"].values() for v in tab["transactions"] if v}
    assert len(tx)==body["calls"] and len(raw)==14400
    assert set(pointers)==set(body["panels"]) and sorted(i for v in pointers.values() for i in v)==list(range(14400))
    for k,ptr in pointers.items():
        vals=body["panels"][k];receipts=vals["transactions"]
        assert len(receipts)==1600 and hx([raw[i] for i in ptr])==vals["outputs"]
        assert np.asarray(vals["grades"]["valid"]).ravel().tolist()==list(map(bool,receipts))
        assert np.asarray(vals["grades"]["nonempty"]).ravel().tolist()==[bool(v and tx[v]["foreground"]) for v in receipts]
    return features(body["panels"]),dict(gpu=pr["gpu"],cpu=pr["cpu"],retained=details["retained"],
            trained=body["trained"],steps=body["steps"],train=body["train"],seconds=body["seconds"],calls=body["calls"])
def summarize(vals):
    singles=f.ARMS[:4];base=vals["Same"]
    vals["Mean"]={k:np.mean([vals[a][k] for a in singles],0) for k in base}
    for a in ("Different",*f.ARMS,"Mean"):
        vals[a+"-Same"]={k:vals[a][k]-v for k,v in base.items()}
    vals["Nonadditive"]={k:vals["All-Same"][k]-4*v for k,v in vals["Mean-Same"].items()}
    return vals
def main(tag,mm):
    ms=mm.split(",")
    assert len(ms)==len(set(ms)) and set(ms)<=set(f.STUDENTS)
    pins=c.pins([HERE,r.HERE,f.HERE,f.DOC,f.register.HERE,Path(b.__file__),Path(p.__file__),Path(st.__file__)])
    checks={};allx={};design={}
    for m in ms:
        task,ref,proof,sig=f.context(m,SEED,"AA");tk=q.r.CachedSize(c.get_tokenizer(m))
        bank=f.f.bank(tk,task,proof,sig)
        ids,ptr,meta=f.f.prompts(tk,task,sig["role"])
        fixed={};record={};values={}
        for arm in ("Same","Different",*f.ARMS):
            read_arm=load if arm in f.ARMS else r.load
            values[arm],record[arm]=read_arm(m,arm,bank,ids,meta,ptr,pins,fixed)
            gpu=record[arm]["gpu"]
            assert read(c.folder(1140 if arm in f.ARMS else 1121,m,SEED,arm,gpu)/"environment.json")["device"]==sig["device"]
        assert len({x["steps"] for x in record.values()})==len(record)==7
        assert len({x["retained"] for x in record.values()})==7
        assert design.setdefault("cases",sig["edit"])==sig["edit"]
        cases=[v["key"] for v in task["Dual"]]
        assert design.setdefault("panel",hx(cases))==hx(cases)
        assert len(set(cases))==len(cases)==200
        checks[m]=dict(fixed=fixed,arms=record,device=sig["device"])
        for k,v in summarize(values).items():allx.setdefault(k,[]).append(v)
        print(m,[(a,round(100*values[a]["Seen_unequal_other_pixel"].mean(),3)) for a in ("Same","Different",*f.ARMS)],flush=True)
    report={k:p.batch(cases,np.ones(200,bool),p.combine(v),seed=11402026) for k,v in allx.items()}
    st.export(c.P/"1140"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=ms,step=f.STEP,design=design,checks=checks,report=report))
def test():
    vals={k:{"dummy":np.full(200,t)} for k,t in zip(("Same","Different",*f.ARMS),(10,7,10,9,8,7,3))}
    a=summarize(vals)
    assert a["Nonadditive"]["dummy"].min()==-1 and a["Mean-Same"]["dummy"].max()==-1.5
    print("1140 passed")
if __name__=="__main__":{"test":test,"main":main}[sys.argv[1]](*sys.argv[2:])
