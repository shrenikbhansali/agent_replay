"""Replay verified dialogue calls on the same or reassigned interfaces."""
import sqlite3
import os,time,sys,collections
import numpy as np
from pathlib import Path
import parent943 as p
from parent943 import br,c,ap,l,read,put,ROOT,hx,sha,CAP
from grade712 import parse,dump
r=br.replay
DOC=ROOT/"notes/944_pre.md"
RULES=r.RULES+("AS",)

def view_indices(x,seed,arm):
    return r.observed(x,seed,"AT" if arm=="AS" else arm)

def selected(tk,b,seed,arm,gens,ok,seqs):
    seen=[];n_in=n_out=0;items=[]
    for i,x in enumerate(b["wave1"]):
        y=[0]*4;chosen=set()
        for j in view_indices(x,seed,arm):
            idx=4*i+j
            seen.append(idx)
            n_in+=len(seqs[idx]);n_out+=len(gens[idx])
            y[j]=int(ok[i][j])
            if y[j]:
                nm,args=parse(l.answer(tk,gens[idx],cap=CAP))
                assert nm and args is not None
                chosen.add(nm+" "+dump(args))
        if chosen:
            assert len(chosen)==1
            items.append((x,y,chosen.pop()))
    assert items
    salt="other" if arm=="Rep" else "shared"
    items.sort(key=lambda t:hx(["944order",int(seed),salt,t[0]["key"]]))
    votes=np.array([y for _,y,tgt in items])
    stat=dict(accepted=int(votes.sum()),covered=len(items),observed=len(seen),choices=hx(seen),inputs=n_in,outputs=n_out,
              by_view=dict(zip(l.VIEWS,votes.sum(0).tolist())),
              targets=hx([(x["key"],y,tgt) for x,y,tgt in items]))
    return items,stat

def blocks(b,items,seed,arm):
    rows=[];moved=0;lift=0
    for i in range(0,len(items),4):
        chunk=items[i:i+4]
        y=np.array([y for x,y,tgt in chunk],float)
        if arm=="AS":
            w=np.zeros_like(y);w[:,1]=1
        else:w=r.alloc(chunk,arm,seed)
        assert np.allclose(w.sum(1),y.sum(1)) and np.min(w)>=0
        step=[]
        for j,(x,_,target) in enumerate(chunk):
            step.extend((x["key"]+"_"+v,p.prompt(b,x,v),target,float(w[j,k])) for k,v in enumerate(l.VIEWS))
        rows.append(step)
        lift+=float(w[y==0].sum())
        moved+=float(np.abs(y-w).sum()/2)
    return rows,dict(credit_on_unsuccessful_or_untried=lift,moved=moved)

def context(m,seed,arm):
    assert arm in RULES
    d,q=p.verified(m,seed)
    b=p.benchmark(seed)
    files=[*p.files(m),Path(__file__),DOC,q,q.with_name("summary.json"),d/"sealed.json"]
    return b,d,q,dict(files=c.pins(files),model=m,seed=str(seed),arm=arm)

def prep(tk,m,seed,arm,b,d,q):
    ok=read(q.with_name("summary.json"))["wave1"]["grades"]["strict"]
    gens=read(d/"generations.json")["wave1"]
    panels=p.panels(tk,b)
    items,stat=selected(tk,b,seed,arm,gens,ok,panels["wave1"])
    steps,move=blocks(b,items,seed,arm)
    rows=l.tokenize(tk,steps)
    assert len(rows)==(stat["covered"]+3)//4
    common=hx([[(i,a,b) for i,a,b,w in step] for step in rows])
    ev=panels["dev_eval"]
    return rows,ev,dict(collect=stat,changes=move,step_hash=hx(rows),common=common,
            eval_hash=hx(ev),orientation=r.orient(b["wave1"],ok) if arm in r.ALL else {})

def run(m,seed,arm):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,d,q,sig=context(m,seed,arm)
    assert not c.dest(944,m,seed,arm).exists()
    folder=c.folder(944,m,seed,arm,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,seed,folder,d/"parent.safetensors")
    rows,ev,info=prep(r.CachedSize(engine.tok),m,seed,arm,b,d,q)
    print("collection",arm,info["collect"],info["changes"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    print("trained",len(rows),"steps",round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",l.generate(engine,ev,cap=CAP))
    assert context(m,seed,arm)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,info=info,bill=bill,
        hashes=c.pins([folder/"adapter.safetensors",folder/"generations.json",folder/"environment.json"]),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,arm):
    b,d,q,sig=context(m,seed,arm)
    folder=c.folder(944,m,seed,arm,job)
    z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig
    assert z["hashes"]==c.pins([folder/"adapter.safetensors",folder/"generations.json",folder/"environment.json"])
    tk=r.CachedSize(c.get_tokenizer(m))
    rows,ev,info=prep(tk,m,seed,arm,b,d,q)
    assert z["info"]==info
    l.checkbill(z["bill"],rows)
    y=l.grade(tk,read(d/"generations.json")["wave1"],b["wave1"],cap=CAP)["strict"]
    assert y.tolist()==read(q.with_name("summary.json"))["wave1"]["grades"]["strict"]
    gen=read(folder/"generations.json")
    res=p.scores(tk,gen,b["dev_eval"],ev)
    print(arm,"all",res["levels"]["all"]["strict"],"novel",res["levels"]["novel"]["strict"],flush=True)
    res.update(model=m,seed=seed,rule=arm,info=info,cost=l.summarize(rows),seconds=z["seconds"],
               nonzero_tokens=sum(len(a)+len(e) for step in rows for _,a,e,w in step if w>0))
    c.certify(folder,c.dest(944,m,seed,arm),res,job)

def pre(m,seed):
    tk=r.CachedSize(c.get_tokenizer(m))
    b=p.benchmark(seed)
    b["wave1"]=b["wave1"][:35]
    y=np.random.default_rng(1).integers(0,2,size=(len(b["wave1"]),4))
    seqs=l.inputs(tk,[p.prompt(b,x,v) for x in b["wave1"] for v in l.VIEWS])
    g=[c.encode(tk,x["call"])+[tk.eos_token_id] if y[i,j] else [tk.eos_token_id] for i,x in enumerate(b["wave1"]) for j in range(4)]
    assert np.array_equal(l.grade(tk,g,b["wave1"],cap=CAP)["strict"],y)
    common={}
    for arm in RULES:
        items,stat=selected(tk,b,seed,arm,g,y,seqs)
        steps,move=blocks(b,items,seed,arm)
        rows=l.tokenize(tk,steps)
        group="four" if arm in r.ALL and arm!="Rep" else arm[0] if arm not in r.ALL else "rep"
        test=hx([stat,[[(i,a,b) for i,a,b,w in step] for step in rows]])
        if group in common:assert common[group]==test
        common[group]=test
        assert abs(l.summarize(rows)["mass"]-stat["accepted"])<1e-6
    print(m,len(RULES),"arms passed",flush=True)

if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

