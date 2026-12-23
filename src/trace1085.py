"""Observe optimizer paths at fixed data and separate per-batch rates from update order."""
import os,time,sys,sqlite3,math,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import ordering1079b as order
from ordering1079b import c,ROOT,br,l,q,ap,read,put,hx,sha,maps,receipt,CAP
from maps1066 import d
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1085_pre.md"
ARMS=("Original","Back","Yoked","Rise","Even","EvenBack","First","Middle","Last","Ends","First8","Last8")
def split(a):
    method,k=a.split("_")
    assert method in ("T","I") and k in ARMS
    return method,k
def context(m,s,a):
    method,k=split(a)
    task,ref,src,path,sig=order.context(m,s,method+"_Identity")
    return task,ref,src,path,dict(model=m,arm=a,seed=s,initial=sig["initial"],
        files={**sig["files"],**c.pins([HERE,DOC,Path(l.__file__),Path(ap.core.__file__)])})
def points(n):return sorted(set([0,1,2,4,n]+list(range(8,n+1,8))))
def indices(n,k):
    idx=list(range(n));assert n>=16
    if k in ("Back","Yoked","EvenBack"):idx.reverse()
    elif k in ("First","Middle","Last","Ends"):
        i,j={"First":(0,1),"Middle":(n//2-1,n//2),"Last":(n-2,n-1),"Ends":(0,n-1)}[k]
        idx[i],idx[j]=idx[j],idx[i]
    elif k=="First8":idx[:8]=idx[:8][::-1]
    elif k=="Last8":idx[-8:]=idx[-8:][::-1]
    else:assert k in ("Original","Rise","Even")
    assert sorted(idx)==list(range(n))
    return idx
def rates(n,k):
    x=[ap.core.adjust(i,n,l.LR) for i in range(n)]
    if k in ("Rise","Yoked"):return x[::-1]
    if k in ("Even","EvenBack"):return [math.fsum(x)/n]*n
    return x
def rearrange(rows,k):
    n=len(rows);idx=indices(n,k);eta=rates(n,k)
    new=[rows[i] for i in idx]
    stamps=[hx(step) for step in rows]
    assert len(set(stamps))==n and Counter(hx(step) for step in new)==Counter(stamps)
    assert l.summarize(rows)==l.summarize(new)
    regular=rates(n,"Original")
    assert math.isclose(math.fsum(regular),math.fsum(eta),rel_tol=1e-14)
    if k in ("Yoked","Original"):assert all(eta[j]==regular[i] for j,i in enumerate(idx))
    if k in ("Back","Rise"):assert all(eta[j]==regular[-i-1] for j,i in enumerate(idx))
    assigned=hx(sorted((stamps[i],eta[j]) for j,i in enumerate(idx)))
    return new,dict(index=idx,eta=eta,reference=hx(rows),batches=hx(sorted(stamps)),exposure=assigned,order=hx(new),
                 checkpoints=points(n))
def probes(tk,task):
    pairs=[];notes=[];text=[]
    for loc in ("practice","Dual"):
        for change in d.EDITS:
            candidates=sorted([x for x in task[loc] if x["edit"]==change],key=lambda x:hx(["1085",loc,x["key"]]))
            for x in candidates[:2]:
                for cur,prev in d.MAIN+d.GENERAL:
                    prompt=d.prompt(x,0,cur,prev)
                    answers=[d.form(d.intended(x,t,cur)) for t in (0,1)]
                    assert answers[0]!=answers[1]
                    text.extend([((len(notes),t),prompt,a,1.) for t,a in enumerate(answers)])
                    notes.append([loc,change,x["key"],cur,prev])
    assert len(notes)==128
    cases=l.tokenize(tk,[text])[0];items=[];anchors=[]
    for j,(i,x,y,w) in enumerate(cases):
        assert i==(j//2,j%2) and y[-1]==tk.eos_token_id
        assert 0<len(y)<=CAP and maps.valid(tk,y) is not None
        items.append((j,x,y))
    for (j,x,u),(k,y,v) in zip(items[::2],items[1::2]):
        assert x==y and u!=v
        t=next(i for i,(p,r) in enumerate(zip(u,v)) if p!=r)
        assert u[t]!=tk.eos_token_id and v[t]!=tk.eos_token_id
        anchors.append((t,v[t]))
    return (items,anchors),dict(pairs=notes,token_hash=hx(items),first=hx(anchors))
def prep(tk,m,s,a,task,ref,src,path):
    method,k=split(a)
    actual,ids,record=order.prep(tk,m,s,method+"_Identity",task,ref,src,path)
    rows,desc=rearrange(actual,k)
    assert desc["reference"]==record["reference"] and desc["batches"]==record["batches"]
    bundles,lookup=probes(tk,task)
    return rows,ids,bundles,dict(base=record["base"],probe=lookup,**desc)
def measure(r,bundles):
    import torch
    items,anchors=bundles
    was=r.net.training
    total=[];first=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.no_grad():
        r.net.eval()
        for batch in ap.core.stepsizes(items,tokens=min(4096,r.budget)):
            ids,target,owner,pos=ap.core.pack(r.tok,batch)
            hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=l.readout(r,hidden[owner,pos]).float()
            scores=-torch.nn.functional.cross_entropy(logits,target,reduction="none")
            begin=0
            for idx,x,y in batch:
                end=begin+len(y)
                total.append(scores[begin:end].sum())
                if idx%2==0:
                    t,alternative=anchors[idx//2]
                    first.append(logits[begin+t,y[t]]-logits[begin+t,alternative])
                begin=end
            assert begin==len(scores)
            del hidden,logits,ids,scores,target,owner,pos
        assert len(first)==128 and len(total)==256
        z=torch.stack(total).reshape(-1,2)
        values=torch.stack([z[:,0],z[:,1],z[:,0]-z[:,1],torch.stack(first)],dim=1)
        out=values.cpu().tolist()
        r.net.train(was)
    assert np.isfinite(out).all()
    return out
def train(r,rows,rates,bundles,lr=l.LR,token_weight=None):
    """Normalize response loss per example, then weight inside the optimizer step.

    Row indices, not dataset IDs, address weights so repeated presentations can
    receive independent masses, including explicit zero-credit control forwards.
    """
    import torch
    core=ap.core
    r.opt=None
    opt=torch.optim.AdamW(r.params,lr=lr,weight_decay=.01,fused=True)
    r.net.train()
    trace={"0":measure(r,bundles)}
    checkpoints=set(points(len(rows)))
    bill=l.summarize(rows)
    bill.update(padded=0,loss=[],grad=[],lr=lr)
    for j,step in enumerate(rows):
        batch=[(i,p,a) for i,(k,p,a,w) in enumerate(step)]
        mass=sum(w for _,_,_,w in step)
        assert mass>0
        for g in opt.param_groups:g["lr"]=rates[j]
        opt.zero_grad(set_to_none=True)
        loss_total=torch.zeros((),device="cuda")
        for micro in core.stepsizes(sorted(batch,key=lambda x:len(x[1])+len(x[2])),tokens=r.budget):
            ids,target,owner,pos=core.pack(r.tok,micro)
            bill["padded"]+=int(ids.numel())
            hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=l.readout(r,hidden[owner,pos])
            losses=torch.nn.functional.cross_entropy(logits.float(),target,reduction="none")
            if token_weight is None:
                weights=torch.tensor([step[i][3]/len(a) for i,p,a in micro],device="cuda",dtype=torch.float32)[owner]
            else:
                weights=torch.tensor([w for i,p,a in micro for w in token_weight(step[i])],device="cuda",dtype=torch.float32)
            loss=(losses*weights).sum()/mass
            loss.backward();loss_total+=loss.detach()
            del ids,hidden,logits,losses,loss,weights
        norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
        opt.step()
        bill["loss"].append(round(float(loss_total),8))
        bill["grad"].append(round(float(norm),7))
        if j+1 in checkpoints:
            trace[str(j+1)]=measure(r,bundles)
            print("snapshot",j+1,flush=True)
    opt.zero_grad(set_to_none=True)
    r.net.eval()
    return bill,trace


def validate(trace,meta):
    assert set(trace)==set(map(str,meta["checkpoints"]))
    for k,t in trace.items():
        v=np.asarray(t,float)
        assert v.shape==(128,4) and np.isfinite(v).all() and np.max(v[:,:2])<=1e-4
        assert np.allclose(v[:,2],v[:,0]-v[:,1],atol=.0001)
def assets(f):return maps.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    task,ref,src,path,sig=context(m,s,a)
    assert not c.dest(1085,m,s,a).exists()
    folder=c.folder(1085,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    tk=q.r.CachedSize(engine.tok)
    rows,ids,bundles,meta=prep(tk,m,s,a,task,ref,src,path)
    print(m,s,a,l.summarize(rows),meta["order"],meta["exposure"],flush=True)
    bill,trace=train(engine,rows,meta["eta"],bundles)
    validate(trace,meta);put(folder/"trace.json",trace)
    ap.core.save(engine,folder/"adapter.safetensors");t1=time.monotonic()
    print("fit",round(t1-t0,1),flush=True)
    raw={}
    for k,t in ids.items():
        raw[k]=l.generate(engine,t,cap=CAP)
        print("completed",k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),design=meta,bill=bill,hashes=assets(folder),trace=sha(folder/"trace.json"),
              seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,src,path,sig=context(m,s,a)
    folder=c.folder(1085,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,bundles,meta=prep(tk,m,s,a,task,ref,src,path)
    assert z["steps"]==hx(rows) and z["design"]==meta
    assert z["trace"]==sha(folder/"trace.json")
    l.checkbill(z["bill"],rows);trace=read(folder/"trace.json");validate(trace,meta)
    table,rendered=maps.collect(tk,task,ref,ids,read(folder/"generations.json"))
    receipt.register(folder,1085,job,m,s,a,dict(details=meta,trace=hx(trace),panels=table,train=z["train"],seconds=z["seconds"],
        peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),rendered)
def pre(m,s,method):
    task,ref,src,path,sig=context(m,s,method+"_Original")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,bundles,meta=prep(tk,m,s,method+"_Original",task,ref,src,path)
    assert meta["order"]==meta["reference"]
    refs={}
    for k in ARMS:
        new,desc=rearrange(rows,k)
        refs[k]=desc["exposure"]
        print(m,s,k,len(new),min(desc["eta"]),max(desc["eta"]),desc["order"][:12],flush=True)
    assert refs["Original"]==refs["Yoked"] and refs["Rise"]==refs["Back"] and refs["Even"]==refs["EvenBack"]
    assert len(set(refs.values()))==len(ARMS)-3
    order.old.tempverify(tk,task,ref)
    print("passed",m,s,method,l.summarize(rows),len(bundles[0]),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
