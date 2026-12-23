"""When names appear, can a learner reverse how it reads true position statements?"""
import os,sys
from pathlib import Path
import numpy as np
import joint1148 as f, report1142 as ancestor
import report1128 as r
from arrays1137 import c,l,q,d,read,sha,hx,st,SEED,ORDERS,ROOT,origin,receipt
from report1128 import p
HERE=Path(__file__).resolve()
def check(n,m,a,pins,pool,mem):
    task,ref,tables,sig=f.context(n,m,SEED,a)
    tk=mem["tk"]
    if "bank" not in mem:
        mem["bank"]=f.bank(n,tk,task,tables,sig["plan"])
        mem["test"]=f.prompts(tk,task,sig["plan"])
    ids,ptr,meta=mem["test"]
    rows,details=f.assign(mem["bank"],tables,sig)
    details.update(tests=meta,eval=hx(ids),ptr=hx(ptr))
    z=st.check(n,m,SEED,a,pins)
    proof=read(c.dest(n,m,SEED,a)/"checked.json");folder=c.folder(n,m,SEED,a,proof["gpu"])
    seal=read(folder/"sealed.json")
    assert proof["sealed"]==sha(folder/"sealed.json") and proof["gpu"]==seal["job"]
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(folder)
    assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
    log=folder/("executed_"+proof["cpu"]+".json")
    assert proof["executed"]==c.pins([log])==z["executed"]
    pins.update(sig["files"]);pins.update(seal["hashes"]);pins.update(proof["registration"])
    pins.update(c.pins([folder/"sealed.json",log]))
    assert seal["details"]==z["details"]==details and seal["steps"]==z["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    assert z["padded"]==seal["bill"]["padded"]
    for k in ("initial","trained"):assert z[k]==seal[k]
    for k,v in dict(initial=z["initial"],padded=z["padded"],design=details["fixed"],cost=details["cost"],
                    evaluation=details["eval"],prompts=meta,indices=hx(ptr),device=read(folder/"environment.json")["device"]).items():
        assert pool.setdefault(k,v)==v
    assert ptr==read(folder/"pointers.json")
    preds=read(folder/"predictions.json");images=read(log)
    assert len(preds)==12800 and len(images)==z["calls"]
    assert set(images)=={i for panel in z["panels"].values() for i in panel["transactions"] if i}
    for k,panel in z["panels"].items():
        assert panel["outputs"]==hx([preds[i] for i in ptr[k]])
        seq=panel["transactions"]
        assert len(seq)==1600 and list(map(bool,seq))==np.asarray(panel["grades"]["valid"]).ravel().tolist()
        assert [bool(x and images[x]["foreground"]) for x in seq]==np.asarray(panel["grades"]["nonempty"]).ravel().tolist()
    info=dict(gpu=proof["gpu"],cpu=proof["cpu"],steps=z["steps"],trained=z["trained"],
        changes=details["changes"],retained=details["retained"],device=read(folder/"environment.json")["device"])
    for counts in details["coverage"]:assert counts==[16]*4+[8 if a[0]==a[1] else 16]
    panels={role:r.matrices({k.replace(role,"Named"):v for k,v in z["panels"].items() if k.startswith(role)})
        for role in f.ROLES}
    return panels,info

def add(x,y,alpha=.5,beta=.5):
    assert set(x)==set(y)
    return {k:alpha*t+beta*y[k] for k,t in x.items()}

def effects(points):
    rows={}
    for role in f.ROLES:
        def compare(a,b):
            return ancestor.stats({"E":points[a][role],"O":points[b][role]})
        for a in f.ARMS:rows[role+a]=compare(a,a)["E"]
        four=compare("EE","OO")["interaction"]
        left,right=("EO","OE") if role=="Named" else ("OE","EO")
        five=compare(left,right)["interaction"]
        same=add(compare("EE",right)["interaction"],compare(left,"OO")["interaction"])
        other=add(compare("EE",left)["interaction"],compare(right,"OO")["interaction"])
        for k in five:
            assert np.allclose(same[k]+other[k],four[k])
            assert np.allclose(same[k]-other[k],five[k])
        for name,v in (("four",four),("five",five),("same",same),("other",other)):
            rows[role+name]=v
    for a in f.ARMS:
        groups=[rows[r0+a] for r0 in f.ROLES]
        t=rows[a]=add(*groups)
        t["all64"]=groups[0]["all32"]*groups[1]["all32"]
        for k in ("pixel","other_pixel","valid"):
            first,second=("even","odd") if a[0]=="E" else ("odd","even")
            seen=(groups[0][k+"_"+first]+groups[1][k+"_"+("even" if a[1]=="E" else "odd")])/2
            t[k+"_seen"]=seen
            t[k+"_other"]=t[k]*2-seen
    for name in ("four","five","same","other"):
        rows[name]=add(*[rows[r0+name] for r0 in f.ROLES])
    rows["Split"]=add(rows["EO"],rows["OE"])
    rows["Together"]=add(rows["EE"],rows["OO"])
    rows["Benefit"]=add(rows["Split"],rows["Together"],1.,-1.)
    for name,label in (("Split","five"),("Together","four")):
        for k in ("pixel","other_pixel","valid"):
            assert np.allclose(rows[name][k+"_seen"]-rows[name][k+"_other"],rows[label][k])
    return rows
def main():
    n=1148;ms=list(f.f.u.STUDENTS)
    pins=c.pins([HERE,f.LOCK,ancestor.HERE,ancestor.earlier.HERE,r.HERE,Path(p.__file__),Path(st.__file__)])
    stats={};checks={}
    for m in ms:
        pool={};records={};mem={"tk":q.r.CachedSize(c.get_tokenizer(m))};points={}
        for a in f.ARMS:
            points[a],records[a]=check(n,m,a,pins,pool,mem)
        for k in ("steps","retained"):assert len({x[k] for x in records.values()})==4
        checks[m]=dict(common=pool,arms=records)
        sub=effects(points)
        for k,z in sub.items():stats.setdefault(k,[]).append(z)
        print(m,[round(100*sub[k]["pixel"].mean(),3) for k in ("four","five","same","other")],flush=True)
    task,_=d.checked()
    units=[v["key"] for v in task["Dual"]]
    assert len(set(units))==len(units)==200
    report={k:p.batch(units,np.ones(200,bool),p.combine(data),seed=11482026) for k,data in stats.items()}
    st.export(c.P/"1148/five.json",dict(job=os.environ["SLURM_JOB_ID"],students=ms,pins=pins,checks=checks,report=report))
def test():
    x=np.zeros((200,4,2,4),dtype=float)
    for i in range(4):
        for j in range(4):x[:,i,:,j]=int((i in (0,3))==(j in (0,3)))
    for policy in ("same","other","either"):
        points={}
        for a in f.ARMS:
            side=points[a]={}
            for j,role in enumerate(f.ROLES):
                v=x if a[j if policy=="same" else 1-j]=="E" else 1-x
                if policy=="either" and a[0]!=a[1]:v=x*0+1
                side[role]=dict(pixel=v,other_pixel=1-v,valid=x*0+1,nonempty=x*0+1)
        z=effects(points);want={"same":1,"other":-1,"either":0}[policy]
        assert np.all(z["four"]["pixel"]==1) and np.all(z["five"]["pixel"]==want)
        assert np.all(z["Benefit"]["all64"]==int(policy=="either"))
        assert np.all(z["same"]["pixel"]==(1+want)/2)
    print("factorial contrasts passed")
if __name__=="__main__":{"test":test,"main":main}[sys.argv[1]]()
