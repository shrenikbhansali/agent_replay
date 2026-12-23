"""Paired replay orders, including unaltered reruns of both practice histories."""
from pathlib import Path
import os,sys,sqlite3,time
from collections import Counter
import prior1067 as old
from prior1067 import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1079_pre.md"
ARMS=("Identity","Reverse","Rotate")+tuple("Mix"+str(i) for i in range(1,7))
def baseline(m,s,method="T"):
    dest=c.dest(1067,m,s,"Strong_"+method)
    proof=read(dest/"checked.json")
    assert sha(dest/"summary.json")==proof["summary"]
    f=c.folder(1067,m,s,"Strong_"+method,proof["gpu"])
    assert sha(f/"sealed.json")==proof["sealed"]
    z=read(f/"sealed.json")
    assert z["job"]==proof["gpu"] and z["hashes"]==maps.assets(f)
    return f,z,c.pins([dest/"checked.json",dest/"summary.json",f/"sealed.json"])
def split(a):
    method,perm=a.split("_")
    assert method in ("T","I") and perm in ARMS
    return method,perm
def context(m,s,a):
    method,perm=split(a)
    task,ref,src,path,sig=old.context(m,s,"Strong_"+method)
    f,z,pins=baseline(m,s,method)
    assert z["sig"]==sig
    key=str((src/"adapter.safetensors").relative_to(ROOT))
    return task,ref,src,path,dict(arm=a,model=m,seed=s,initial=sig["files"][key],
               files={**sig["files"],**pins,**c.pins([HERE,DOC,Path(old.__file__)])})
def rearrange(rows,perm):
    n=len(rows)
    idx=list(range(n));assert n>=8
    if perm=="Reverse":idx.reverse()
    elif perm=="Rotate":idx=idx[n//2:]+idx[:n//2]
    elif perm!="Identity":
        assert perm in ARMS
        idx.sort(key=lambda i:hx(["1079",perm,i]))
    assert sorted(idx)==list(range(n))
    seq=[rows[i] for i in idx]
    stamp=[hx(step) for step in rows]
    assert len(set(stamp))==n and Counter(stamp)==Counter(hx(step) for step in seq)
    assert (hx(rows)==hx(seq))==(perm=="Identity")
    assert l.summarize(seq)==l.summarize(rows)
    return seq,dict(positions=idx,batches=hx(sorted(stamp)),reference=hx(rows),order=hx(seq))
def prep(tk,m,s,a,task,ref,src,path):
    method,perm=split(a)
    original,ids,details=old.prep(tk,m,s,"Strong_"+method,task,ref,src,path)
    f,z,pins=baseline(m,s,method)
    assert z["steps"]==hx(original) and z["design"]==details
    l.checkbill(z["bill"],original)
    rows,order=rearrange(original,perm)
    return rows,ids,dict(base=details,**order)
def status(m,s,a,rows,meta):
    print(m,s,a,l.summarize(rows),meta["reference"],meta["order"],flush=True)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,ref,src,path,sig=context(m,s,a)
    assert not c.dest(1079,m,s,a).exists()
    folder=c.folder(1079,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    tk=q.r.CachedSize(engine.tok)
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    status(m,s,a,rows,meta)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("fit",round(t1-t0,2),flush=True)
    raw={}
    for k,t in ids.items():
        raw[k]=l.generate(engine,t,cap=CAP)
        print("completed",k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),design=meta,bill=bill,hashes=maps.assets(folder),
            seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,src,path,sig=context(m,s,a)
    folder=c.folder(1079,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==maps.assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,m,s,a,task,ref,src,path)
    assert z["steps"]==hx(rows) and z["design"]==meta
    l.checkbill(z["bill"],rows)
    table,rendered=maps.collect(tk,task,ref,ids,read(folder/"generations.json"))
    receipt.register(folder,1079,job,m,s,a,dict(details=meta,panels=table,train=z["train"],seconds=z["seconds"],
        peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),rendered)
def pre(m,s,method="T"):
    task,ref,src,path,sig=context(m,s,method+"_Identity")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,m,s,method+"_Identity",task,ref,src,path)
    status(m,s,method+'_Identity',rows,meta)
    keys=set()
    for perm in ARMS:
        changed,d=rearrange(rows,perm)
        assert d["batches"]==meta["batches"] and d["order"] not in keys
        keys.add(d["order"])
    old.tempverify(tk,task,ref)
    print("passed",m,s,method,len(keys),l.summarize(rows),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

