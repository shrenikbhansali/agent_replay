"""Canonical approved paraphrases with all protocol choices preserved."""
import sqlite3,sys,os
from pathlib import Path
from collections import Counter
import numpy as np
import read1121 as f
from read1121 import c,l,st,q,t,origin,read,hx,sha,ROOT,SEED,receipt,ARMS,ORDERS,FORMS
import report1066 as b
from report1066 import p
HERE=Path(__file__).resolve()
def features(panels):
    old=b.features(panels["Full_Dual"],"Dual")
    fields=("pixel","pixel_M","pixel_X","pixel_all","valid","other_pixel","other_pixel_M","other_pixel_X",
             "wrong_nonempty","copy","copy_M","copy_X","geo","wrong_geo")
    d={"Full_"+k:old[k] for k in fields}
    for name in FORMS:
        observations=[b.features(panels[name+o+"_Dual"],"Dual") for o in ORDERS]
        for k in fields:
            a=np.stack([r[k] for r in observations])
            assert a.shape==(4,200)
            for j,o in enumerate(ORDERS):
                if k in ("pixel","pixel_all","other_pixel","valid"):
                    d[name+"_"+o+"_"+k]=a[j]
            if k=="pixel_all":d[name+"_all32"]=a.min(0)
            for label,where in (("equal",[0,3]),("unequal",[1,2])):
                d[name+"_"+label+"_"+k]=a[where].mean(0)
            d[name+"_"+k]=a.mean(0)
        for suffix in ("","_M","_X"):
            a=d[name+"_equal_pixel"+suffix];b0=d[name+"_unequal_other_pixel"+suffix]
            c0=d[name+"_unequal_pixel"+suffix];h=d[name+"_equal_other_pixel"+suffix]
            d[name+"_order"+suffix]=(a+b0)/2
            d[name+"_inverse"+suffix]=(c0+h)/2
            assert np.all((a+b0+c0+h)<=2)
        d[name+"_location"]=(d[name+"_equal_geo"]+d[name+"_unequal_wrong_geo"])/2
    d["all64"]=d["Seen_all32"]*d["New_all32"]
    return d
def load(m,arm,bank0,tests,meta,pointers,pins,fixed):
    rows,details=f.assign(bank0,arm)
    details.update(tests=meta,eval=hx(tests),ptr=hx(pointers))
    body=st.check(1121,m,SEED,arm,pins)
    pr=read(c.dest(1121,m,SEED,arm)/"checked.json")
    out=c.folder(1121,m,SEED,arm,pr["gpu"])
    seal=read(out/"sealed.json");log=out/("executed_"+pr["cpu"]+".json")
    assert pr["sealed"]==sha(out/"sealed.json") and seal["hashes"]==origin.base.assets(out)
    assert pr["registration"]==c.pins([receipt.HERE,receipt.DOC])
    assert pr["gpu"]==seal["job"] and seal["sig"]==f.context(m,SEED,arm)[3]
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
def contrasts(d):
    for left,right in (("Same","Different"),("Mix","Same"),("Mix","Different")):
        d[left+"-"+right]={k:v-d[right][k] for k,v in d[left].items()}
    d["Mix-Mid"]={k:v-.5*(d["Same"][k]+d["Different"][k]) for k,v in d["Mix"].items()}
    return d
def main(tag,mm):
    models=mm.split(",");assert len(set(models))==len(models)
    pins=c.pins([HERE,f.HERE,f.DOC,f.LOCK,t.HERE,t.DOC,Path(st.__file__),Path(b.__file__),Path(p.__file__)])
    gate=read(f.LOCK)
    teacher,role=gate["chosen"];assert gate["passing"][0]==gate["chosen"]
    task,ref,proof=t.history(teacher,pins,True)
    region=[r["key"] for r in task["Dual"]]
    out={};checks={}
    for m in models:
        tk=q.r.CachedSize(c.get_tokenizer(m))
        sig=f.context(m,SEED,"Same")[3]
        bank0=f.bank(tk,task,proof,sig)
        tests,pointers,meta=f.prompts(tk,task,role)
        fixed={};arms={};z={}
        for a in ARMS:z[a],arms[a]=load(m,a,bank0,tests,meta,pointers,pins,fixed)
        assert all(len({arm[k] for arm in arms.values()})==3 for k in ("retained","steps"))
        checks[m]=dict(fixed=fixed,arms=arms)
        for key,v in contrasts(z).items():out.setdefault(key,[]).append(v)
        print(m,[(a,round(z[a]["Seen_order"].mean()*100,2),round(z[a]["New_order"].mean()*100,2)) for a in ARMS],flush=True)
    report={k:p.batch(region,np.ones(200,bool),p.combine(tabs),seed=11212026) for k,tabs in out.items()}
    st.export(c.P/"1121"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,students=models,chosen=gate["chosen"],
            gate=gate["candidates"][teacher][role],checks=checks,report=report))
if __name__=="__main__":main(*sys.argv[1:])

