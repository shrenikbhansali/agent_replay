"""Build a balanced history of tool learning and log the first full practice panel."""
import sqlite3
from pathlib import Path
import sys,os,time,collections
import numpy as np
import cxlearn938 as l
from cxlearn938 import c,ap,ROOT,sha,put,read,hx
DOC=ROOT/"notes/938_pre.md"

def benchmark(seed):
    b=ap.build_apigen_stream()
    names=sorted(b["tools"],key=lambda nm:hx(["release938",str(seed),nm]))
    b["releases"]=[sorted(names[i:i+8]) for i in range(0,32,8)]
    b["stage_of"]={n:i//8 for i,n in enumerate(names)}
    for group in ("teach","archive","wave1","wave2","dev_eval"):
        for x in b[group]:x["at"]=b["stage_of"][x["action"]]
    all_x=[x for k in ("teach","wave1","wave2","dev_eval") for x in b[k]]
    assert len({x["key"] for x in all_x})==1280
    assert len({" ".join(x["q"].lower().split()) for x in all_x})==1280
    assert len(set(x["action"] for x in all_x))==32 and sum(x["novel_strict"] for x in b["dev_eval"])==162
    return b

def stage(b,seed,st):
    incoming=sorted([x for x in b["teach"] if x["at"]==st],
                    key=lambda x:hx(["teach938",int(seed),st,x["key"]]))
    earlier=[x for x in b["archive"] if x["at"]<st]
    old=[]
    for i in range(4):
        old+=sorted(earlier,key=lambda x:hx(["old938",int(seed),st,i,x["key"]]))
    g=4 if not st else 2
    steps=[]
    for i in range(0,len(incoming),g):
        records=incoming[i:i+g]+(old[i:i+g] if st else [])
        step=[(x["key"]+"_"+v,l.prompt(x,v,b,st),x["call"],.25) for x in records for v in l.VIEWS]
        assert len(step)==16
        steps.append(step)
    assert len(steps)==(32 if st else 16)
    return steps

def context(m,seed):
    assert m in l.MODELS and 93801<=int(seed)<93900
    b=benchmark(seed)
    files=[*c.basefiles(m),Path(l.__file__),Path(__file__),DOC]
    return b,dict(files=c.pins(files),dataset=hx(b),model=m,seed=str(seed))

def collections_for(tk,b):
    return {k:l.inputs(tk,l.panel(items,b)) for k,items in l.requests(b).items()}

def location(m,seed,job):
    return c.folder(938,m,seed,"B",job)

def verified(m,seed):
    check=c.dest(938,m,seed,"B")/"checked.json"
    x=read(check);job=x["gpu"]
    d=location(m,seed,job)
    assert sha(check.with_name("summary.json"))==x["summary"] and sha(d/"sealed.json")==x["sealed"]
    z=read(d/"sealed.json")
    assert z["job"]==job and z["sig"]==context(m,seed)[1]
    assert z["hashes"]==c.pins([d/"parent.safetensors",d/"environment.json",d/"generations.json"])
    return d,check

def run(m,seed):
    import torch
    job=os.environ["SLURM_JOB_ID"]
    t0=time.monotonic()
    b,sig=context(m,seed)
    d=location(m,seed,job)
    d.mkdir(exist_ok=False)
    r=l.init(m,seed,d)
    bills=[];step_hash=[]
    for st in range(4):
        rows=l.tokenize(r.tok,stage(b,seed,st))
        step_hash.append(hx(rows))
        bills.append(l.train(r,rows))
        print("stage",st,"loss",np.mean(bills[-1]["loss"]),"seconds",round(time.monotonic()-t0,2),flush=True)
    ap.core.save(r,d/"parent.safetensors")
    panels=collections_for(r.tok,b)
    gens={}
    for k,p in panels.items():
        gens[k]=l.generate(r,p)
        print("panel",k,len(p),"seconds",round(time.monotonic()-t0,2),flush=True)
    put(d/"generations.json",gens)
    assert sig==context(m,seed)[1]
    put(d/"sealed.json",dict(sig=sig,job=job,bills=bills,steps=step_hash,eval_inputs=hx(panels),
        hashes=c.pins([d/"parent.safetensors",d/"environment.json",d/"generations.json"]),
        elapsed=time.monotonic()-t0,peak_memory=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed):
    d=location(m,seed,job);o=c.dest(938,m,seed,"B")
    b,sig=context(m,seed);z=read(d/"sealed.json")
    assert z["job"]==job and z["sig"]==sig
    assert z["hashes"]==c.pins([d/"parent.safetensors",d/"environment.json",d/"generations.json"])
    env=read(d/"environment.json")
    assert env["max_logit_diff"]<.25 and env["model"]==m and env["seed"]==int(seed)
    tk=c.get_tokenizer(m)
    for st in range(4):
        rows=l.tokenize(tk,stage(b,seed,st))
        assert z["steps"][st]==hx(rows)
        l.checkbill(z["bills"][st],rows)
    panels=collections_for(tk,b)
    assert z["eval_inputs"]==hx(panels)
    gens=read(d/"generations.json")
    summary=dict(model=m,seed=seed,training_steps=sum(x["steps"] for x in z["bills"]),seconds=z["elapsed"])
    for k,items in l.requests(b).items():
        g=l.grade(tk,gens[k],items)
        summary[k]=dict(levels=l.report(g,items),grades={key:x.tolist() for key,x in g.items()},
                       inputs=sum(map(len,panels[k])),outputs=sum(map(len,gens[k])))
        print(k,summary[k]["levels"]["all"]["strict"],flush=True)
        if k=="wave1":
            y=g["strict"];u=y.sum(1)
            v=np.array([x["action"] for x in items])
            cover={nm:int((u[v==nm]>0).sum()) for nm in b["tools"]}
            summary["support"]=dict(covered=int((u>0).sum()),accepted=int(u.sum()),successes_per_tool=cover,
                           movable=int((y[:,0]*y[:,3]!=y[:,1]*y[:,2]).sum()))
    c.certify(d,o,summary,job)

def pre(m,seed):
    b,sig=context(m,seed)
    print(sig["dataset"],[len(stage(b,seed,s)) for s in range(4)])

if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

