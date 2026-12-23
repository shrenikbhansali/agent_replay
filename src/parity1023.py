"""Replay parity on transcript length, earlier spelling and current spelling per actual edit."""
import os,sys,time,sqlite3,itertools
from collections import Counter
from pathlib import Path
import numpy as np
import edit985 as base
from edit985 import r,h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,dump,state
DOC=ROOT/"notes/1023_pre.md"
FACT=list(itertools.product((0,1),repeat=3)) # suffix then full
COUPLED=("TailConflict","FullConflict","NeedConflict","OtherConflict","Independent")
RULES=COUPLED+("Always","Never")
def context(m,s,a):
    assert a in RULES
    b,d,w,book,bundle,sig=base.context(m,s,"Tail_Conflict")
    return b,d,w,book,bundle,dict(sig,arm=a,files={**sig["files"],**c.pins([DOC,Path(__file__)])})
def credit(rule,hidden):
    assert rule in RULES
    if rule=="Independent":return [.125]*8
    if rule in ("NeedConflict","OtherConflict"):
        rule="TailConflict" if (rule=="NeedConflict")==hidden else "FullConflict"
    weights=[]
    for f,m,p in FACT:
        if rule in ("Always","Never"):want=rule=="Always"
        else:want=(f==0)==(rule=="TailConflict")
        weights.append(.25*int((m!=p)==want))
    return weights
def design(b,items,book):
    links,census=base.linked(b,items)
    blocks=[]
    for rule in ("Tail_Agreement","Full_Agreement"):
        rows,j=base.encode(b,items,book,rule)
        if blocks:assert j==meta
        meta=j
        blocks.append(rows)
    steps=[];need=[]
    for tail,full in zip(*blocks,strict=True):
        assert len(tail)==len(full) and len(tail)%4==0
        step=[]
        for offset in range(0,len(tail),4):
            key=tail[offset][0][:-3]
            need.append(bool(links[key]["hidden"]))
            for j,rr in enumerate((tail,full)):
                for k0 in range(offset,offset+4):
                    k0name,z,y,wt=rr[k0]
                    assert k0name[:-3]==key
                    step.append((str(j)+"_"+k0name,z,y,.125))
        steps.append(step)
    assert meta["census"]==census and meta["n_links"]==len(need)
    return steps,need,meta
def table(wt,cols):
    return [sum(w for w,c0 in zip(wt,FACT) if tuple(c0[k] for k in cols)==goal)
            for goal in itertools.product((0,1),repeat=len(cols))]
def allocation(tokenized,need,a):
    actual=[];total=np.zeros(8);n=0;hist=[]
    for step in tokenized:
        active=[]
        for i in range(0,len(step),8):
            row=step[i:i+8];assert len(row)==8
            w=credit(a,need[n]);n+=1;total+=w
            assert sum(w)==1
            for j in range(3):assert table(w,[j])==[.5,.5]
            for cols in [(0,1),(0,2)]+([(1,2)] if a in COUPLED else []):
                assert table(w,cols)==[.25]*4
            for j in range(2):
                ids=[k for k,(_,m,p0) in enumerate(FACT) if m==j]
                assert len({tuple(row[k][2]) for k in ids})==1
            for part in (1,2):
                # Equivalent counts in integer eighths to avoid numerical tolerances.
                paid=Counter();allids=Counter()
                for elt,mass in zip(row,w):
                    allids.update(elt[part])
                    if mass:paid.update(elt[part]*int(mass*8))
                assert paid==allids
            active.extend((k,x,y,mass) for (k,x,y,_),mass in zip(row,w,strict=True))
        actual.append(active)
    assert n==len(need)
    return actual,total.tolist()
def trainset(tk,b,d,book,m,s,a,pool=None):
    items,stat=r.select(tk,b,d,s) if pool is None else pool
    steps,need,info=design(b,items,book)
    tokenized=l.tokenize(tk,steps)
    rows,total=allocation(tokenized,need,a)
    assert l.summarize(rows)["mass"]==len(need)
    return rows,dict(**info,allocation=total,need=hx(need),n_need=sum(need),common=hx(tokenized),step_hash=hx(rows),
                     collect=stat,dictionary=hx(book))
def prep(tk,b,d,book,bundle,m,s,a):
    rows,j=trainset(tk,b,d,book,m,s,a)
    ids=l.inputs(tk,bundle[3])
    assert len(ids)==1670 and max(map(len,ids))+CAP<=4096
    return rows,ids,dict(**j,eval_hash=hx(ids))

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,d,w,book,bundle,sig=context(m,s,a)
    assert not c.dest(1023,m,s,a).exists()
    folder=c.folder(1023,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,details=prep(q.r.CachedSize(engine.tok),b,d,book,bundle,m,s,a)
    print("links",details["census"],a,len(rows),flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",len(rows),round(t1-t0,2),flush=True)
    put(folder/"generations.json",l.generate(engine,ev,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,True),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,d,w,book,bundle,sig=context(m,s,a)
    folder=c.folder(1023,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,details=prep(tk,b,d,book,bundle,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    result=state.state.analyze(bundle,y,tk)
    result.update(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),
        seconds=z["seconds"],prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],
        inputs=sum(map(len,ev)),outputs=sum(map(len,y)),ids=details["eval_hash"])
    c.certify(folder,c.dest(1023,m,s,a),result,job)

def weights(m,s,a):
    *_,sig=context(m,s,a)
    cert=c.dest(1023,m,s,a)/"checked.json";z=read(cert)
    folder=c.folder(1023,m,s,a,z["gpu"]);j=read(folder/"sealed.json")
    assert z["sealed"]==sha(folder/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
    assert j["job"]==z["gpu"] and j["sig"]==sig and j["hashes"]==r.assets(folder,True)
    return folder/"adapter.safetensors",[cert,folder/"sealed.json"]

def pre(m,s="94301"):
    b,d,w,book,bundle,sig=context(m,s,"TailConflict")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,stat=r.select(tk,b,d,s)
    steps,need,info=design(b,items,book)
    tokenized=l.tokenize(tk,steps)
    for a in RULES:
        rows,total=allocation(tokenized,need,a)
        assert l.summarize(rows)["nonzero"]==len(need)*(8 if a=="Independent" else 4)
    print(m,"passed",l.summarize(rows),sum(need),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
