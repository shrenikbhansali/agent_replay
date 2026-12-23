"""One-step-of-history replay controls from a shared, balanced, verified parent."""
import sqlite3
import os,sys,collections,itertools,time
from pathlib import Path
import numpy as np
import parent938 as p
from cxlearn938 import c,ap,ROOT,read,put,sha,hx
from grade712 import parse,dump
import cxlearn938 as l
from weights879 import allocation,margins
from fractions import Fraction
DOC=ROOT/"notes/939_pre.md"
ALL=("T","I","C","U","H","D","G","Rep")
ONE=("RT","RF","RU","RD","AT","AF","AU","AD","DD")
RULES=ALL+ONE

class CachedSize:
    """The full-vocabulary count in the fast tokenizer can be linear in V."""
    def __init__(self,tk):
        self.tk=tk
        self.size=len(tk)
    def __len__(self):
        return self.size
    def __call__(self,*args,**kwargs):
        return self.tk(*args,**kwargs)
    def __getattr__(self,attr):
        return getattr(self.tk,attr)

def draw(key,seed,lab):
    return int(hx(["display939",key,int(seed),lab])[:8],16)%4

def observed(x,seed,rule):
    if rule in ALL:return range(4)
    return [dict(R=draw(x["key"],seed,"obs"),A=3,D=0)[rule[0]]]

def targets(tk,items,gens,ok,seed,rule,seqs):
    """Use only selected accepted proposals for the target. Identity fields are for logging."""
    assert len(gens)==len(seqs)==4*len(items) and len(ok)==len(items)
    out=[];replay=[];obs=[];seen=collections.Counter();acc=collections.Counter();risk={}
    n_in=n_out=0
    for i,x in enumerate(items):
        y=[0]*4;chosen=set()
        for j in observed(x,seed,rule):
            ix=4*i+j
            n_in+=len(seqs[ix]);n_out+=len(gens[ix])
            seen[l.VIEWS[j]]+=1
            obs.append(ix)
            y[j]=int(ok[i][j])
            if not y[j]:continue
            nm,args=parse(c.unpack(tk,"",gens[ix]))
            assert nm and args is not None
            chosen.add(nm+" "+dump(args))
            acc[l.VIEWS[j]]+=1
        if not chosen:continue
        assert len(chosen)==1
        out.append((x,y,chosen.pop()))
    salt="rep" if rule=="Rep" else "shared"
    out.sort(key=lambda t:hx(["order939",int(seed),salt,t[0]["key"]]))
    assert out
    stat=dict(observed=len(obs),accepted=sum(acc.values()),covered=len(out),
              attempts=dict(seen),by_view=dict(acc),selected=hx(obs),
              inputs=n_in,outputs=n_out,targets=hx([(x["key"],y,tgt) for x,y,tgt in out]))
    return out,stat

def alloc(chunk,rule,seed):
    yy=np.array([y for _,y,_ in chunk],float)
    n=yy.sum(1)
    if rule=="Rep":w=yy
    elif rule=="G":w=n[:,None]*(yy.sum(0)/yy.sum())
    elif rule in ALL:w=allocation(yy)[rule]
    elif rule[1]=="F":
        w=np.eye(4)[[draw(x["key"],seed,"fresh") for x,_,_ in chunk]]
    else:w=allocation(yy)[rule[1]]
    assert w.shape==yy.shape and (w>=0).all() and np.allclose(w.sum(1),n)
    if rule in ("T","RT","AT","Rep","DD"):assert np.array_equal(w,yy)
    if rule in ("I","C"):assert np.allclose(margins(w),margins(yy))
    if rule in ("C","G"):assert np.allclose(w.sum(0),yy.sum(0))
    return w

def blocks(b,samples,seed,rule):
    steps=[];added=0.;moved=0.
    for j in range(0,len(samples),4):
        chunk=samples[j:j+4];w=alloc(chunk,rule,seed)
        y=np.array([a for x,a,t in chunk],float)
        added+=float(w[y==0].sum())
        moved+=float(np.abs(y-w).sum())/2
        step=[]
        for k,(x,_,target) in enumerate(chunk):
            for vi,v in enumerate(l.VIEWS):
                step.append((x["key"]+"_"+v,l.prompt(x,v,b),target,float(w[k,vi])))
        steps.append(step)
    return steps,dict(credit_on_unsuccessful_or_untried=added,moved=moved)

def orient(items,y):
    score=collections.defaultdict(Fraction)
    for x,(d,f,r,a) in zip(items,y,strict=True):
        score[x["action"]]+=Fraction(int(d*a-f*r),max(1,int(d+f+r+a)))
    return {k:(1 if v>0 else (-1 if v<0 else 0)) for k,v in score.items()}

def context(m,seed,rule):
    assert rule in RULES
    d,q=p.verified(m,seed)
    b=p.benchmark(seed)
    files=[*c.basefiles(m),Path(l.__file__),Path(p.__file__),Path(__file__),DOC,p.DOC,
           q,q.with_name("summary.json"),d/"sealed.json"]
    return b,d,q,dict(files=c.pins(files),data=hx(b),model=m,seed=str(seed),rule=rule)

def prep(tk,m,seed,rule,b,d,q):
    ok=read(q.with_name("summary.json"))["wave1"]["grades"]["strict"]
    gens=read(d/"generations.json")["wave1"]
    seqs=l.inputs(tk,l.panel(b["wave1"],b))
    samples,stat=targets(tk,b["wave1"],gens,ok,seed,rule,seqs)
    steps,move=blocks(b,samples,seed,rule)
    rows=l.tokenize(tk,steps)
    dev=l.inputs(tk,l.panel(b["dev_eval"],b))
    assert len(rows)==(stat["covered"]+3)//4
    body=[[(i,a,b) for i,a,b,w in step] for step in rows]
    return rows,dev,dict(collect=stat,changes=move,step_hash=hx(rows),common=hx(body),
            eval_hash=hx(dev),orientation=orient(b["wave1"],ok) if rule in ALL else {})

def run(m,seed,rule):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    b,parent,q,sig=context(m,seed,rule)
    assert not c.dest(939,m,seed,rule).exists()
    d=c.folder(939,m,seed,rule,job)
    d.mkdir(exist_ok=False)
    r=l.init(m,seed,d)
    ap.core.loadweights(r,parent/"parent.safetensors")
    rows,ev,info=prep(CachedSize(r.tok),m,seed,rule,b,parent,q)
    print("teaching",rule,info["collect"],info["changes"],flush=True)
    bill=l.train(r,rows)
    ap.core.save(r,d/"adapter.safetensors")
    print("trained",bill["steps"],"steps in",round(time.monotonic()-t0,2),flush=True)
    put(d/"generations.json",l.generate(r,ev))
    assert sig==context(m,seed,rule)[-1]
    put(d/"sealed.json",dict(job=job,sig=sig,info=info,bill=bill,
        hashes=c.pins([d/"adapter.safetensors",d/"generations.json",d/"environment.json"]),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,rule):
    d=c.folder(939,m,seed,rule,job)
    z=read(d/"sealed.json")
    b,parent,q,sig=context(m,seed,rule)
    assert sig==z["sig"] and z["job"]==job
    assert c.pins([d/"adapter.safetensors",d/"generations.json",d/"environment.json"])==z["hashes"]
    tk=CachedSize(c.get_tokenizer(m))
    rows,ev,info=prep(tk,m,seed,rule,b,parent,q)
    assert info==z["info"]
    l.checkbill(z["bill"],rows)
    assert abs(z["bill"]["mass"]-info["collect"]["accepted"])<1.e-6
    # Audit accepted targets with the local reference grader after training.
    items=b["wave1"]; g=read(parent/"generations.json")["wave1"]
    y=l.grade(tk,g,items)["strict"]
    assert y.tolist()==read(q.with_name("summary.json"))["wave1"]["grades"]["strict"]
    if rule in ALL:assert info["orientation"]==orient(items,y)
    proposals=read(d/"generations.json")
    scores=l.grade(tk,proposals,b["dev_eval"])
    report=l.report(scores,b["dev_eval"])
    print(rule,"all",report["all"]["strict"],"novel",report["novel"]["strict"],flush=True)
    summary=dict(model=m,seed=seed,rule=rule,info=info,levels=report,
                 grades={k:v.tolist() for k,v in scores.items()},cost=l.summarize(rows),
                 nonzero_tokens=sum(len(pi)+len(yi) for batch in rows for k,pi,yi,w in batch if w>0),
                 inputs=sum(map(len,ev)),outputs=sum(map(len,proposals)),seconds=z["seconds"])
    c.certify(d,c.dest(939,m,seed,rule),summary,job)

def pre():
    rng=np.random.default_rng(939)
    b=p.benchmark("93801")
    n=0
    for u in range(1,5):
        for _ in range(9):
            arr=rng.integers(1,16,size=u)
            for rule in RULES:
                chunk=[]
                for x,a in zip(b["wave1"][:u],arr):
                    y=[int(bool(a&(1<<j))) for j in range(4)]
                    if rule in ONE:y=np.eye(4,dtype=int)[list(observed(x,93801,rule))[0]].tolist()
                    chunk.append((x,y,x["call"]))
                w=alloc(chunk,rule,93801)
                if rule in ONE and rule[1]=="U":assert np.allclose(w,.25)
                n+=1
    print(n,"allocation checks")

if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

