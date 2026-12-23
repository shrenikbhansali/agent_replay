"""Run and independently verify 959. Prior H0 results are fixed by 943 and 945."""
import os,sys,time
from pathlib import Path
import numpy as np
import cross959 as x
from cross959 import p,q,v,br,c,ap,l,hx,ROOT,CAP
from cx937 import read,sha,put

def register(m):
    if m in ("ms24","phi14"):
        import wide956
        wide956.register()

def reuse(m,s,study,arm):
    cert=c.dest(study,m,s,arm)/"checked.json"
    check=read(cert)
    raw=c.folder(study,m,s,arm,check["gpu"])
    seal=raw/"sealed.json";tokens=raw/"generations.json"
    z=read(seal)
    assert z["job"]==check["gpu"] and check["sealed"]==sha(seal)
    assert check["summary"]==sha(cert.with_name("summary.json"))
    assert z["hashes"][str(tokens.relative_to(ROOT))]==sha(tokens)
    return raw,z,[cert,cert.with_name("summary.json"),seal,tokens]

def context(m,s,a):
    register(m)
    assert a in x.TASKS
    b,priorsig=p.context(m,s)
    par,cert=p.verified(m,s)
    prompts,info=x.design(b)
    sources=[*v.files(m),Path(__file__),Path(x.__file__),x.DOC,cert,cert.with_name("summary.json"),par/"sealed.json"]
    weights=None;prior=None
    if a=="H0":
        weights=par/"parent.safetensors"
        folder,z,paths=reuse(m,s,945,"B")
        assert z["sig"]==v.context(m,s,"B")[-1]
        prior=(folder,z)
        sources.extend(paths+[weights])
    sig=dict(files=c.pins(sources),model=m,seed=s,arm=a,menu=hx(prompts),metadata=hx(info),release=b["release"])
    return b,prompts,info,weights,par,prior,sig

def eval_inputs(tk,b,prompts,other=None):
    rows,vinfo=v.design(b)
    ev=dict(panel=l.inputs(tk,rows),other=l.inputs(tk,prompts["E1"]))
    if other is not None:
        queries=[p.prompt(other,r,w) for r in other["dev_eval"] for w in l.VIEWS]
        ev["original"]=l.inputs(tk,queries)
    assert all(max(map(len,ids))+CAP<=4096 for ids in ev.values())
    return ev

def paths(folder,a):
    names=["environment.json","generations.json"]
    if a=="H1":names.append("parent.safetensors")
    return c.pins([folder/n for n in names])

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];start=time.monotonic()
    b,prompts,info,weights,par,prior,sig=context(m,s,a)
    assert not c.dest(959,m,s,a).exists()
    folder=c.folder(959,m,s,a,job);folder.mkdir(exist_ok=False)
    agent=br.init(m,s,folder,weights)
    other=None;bills=[];stages=[]
    if a=="H1":
        other=x.oldbook(b)
        for j in range(5):
            orig,alt,key=x.paired_stage(b,other,s,j)
            train=l.tokenize(agent.tok,alt)
            stages.append(dict(ids=hx(train),pairs=key))
            bills.append(l.train(agent,train))
            print(m,a,"stage",j,"steps",len(train),"loss",round(np.mean(bills[-1]["loss"]),4),
                  "s",round(time.monotonic()-start,1),flush=True)
        ap.core.save(agent,folder/"parent.safetensors")
    ev=eval_inputs(agent.tok,b,prompts,other)
    if prior:assert prior[1]["ids"]==hx(ev["panel"])
    generated={}
    for k,ids in ev.items():
        if prior and k=="panel":continue
        generated[k]=l.generate(agent,ids,cap=CAP)
        print(k,len(ids),"s",round(time.monotonic()-start,1),flush=True)
    put(folder/"generations.json",generated)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(sig=sig,job=job,steps=stages,bills=bills,eval_ids={k:hx(ids) for k,ids in ev.items()},
        hashes=paths(folder,a),seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,prompts,info,weights,par,prior,sig=context(m,s,a)
    folder=c.folder(959,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==paths(folder,a)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    other=None;baseline=read(par/"sealed.json")
    if a=="H1":
        other=x.oldbook(b)
        assert len(z["steps"])==len(z["bills"])==5
        for j in range(5):
            orig,alt,key=x.paired_stage(b,other,s,j)
            before=l.tokenize(tk,orig);train=l.tokenize(tk,alt)
            assert hx(before)==baseline["steps"][j]
            assert z["steps"][j]==dict(ids=hx(train),pairs=key)
            l.checkbill(z["bills"][j],train)
            l.checkbill(baseline["bills"][j],before)
    else:assert z["steps"]==z["bills"]==[]
    ev=eval_inputs(tk,b,prompts,other)
    assert z["eval_ids"]=={k:hx(ids) for k,ids in ev.items()}
    raw=read(folder/"generations.json")
    if prior:
        assert prior[1]["ids"]==hx(ev["panel"]) and set(raw)=={"other"}
        raw["panel"]=read(prior[0]/"generations.json")
    assert set(raw)==set(ev) and all(len(raw[k])==len(y) for k,y in ev.items())
    gens=dict(F=raw["panel"][::4],E0=raw["panel"][1::4],E1=raw["other"],C=raw["panel"][2::4])
    report=x.grades(b,prompts,info,gens,tk)
    check=v.score(tk,raw["panel"],b,info)
    for j,view in enumerate(["F","E0","C"]):
        assert report[view]["direct"]==check["exact"][:,j].tolist()
        # Three-way mapping agrees whenever the original two-way map is already right.
        assert np.all(check["aligned_exact"][:,j]<=np.asarray(report[view]["reconciled"]))
    if prior:
        known=read(c.dest(945,m,s,"B")/"summary.json")
        assert known["grades"]=={k:X.tolist() for k,X in check.items()} and known["info"]==info
    history=None
    if a=="H1":
        shifted=[v.shift(row,b["books"]["1"]) for row in b["dev_eval"]]
        history=p.scores(tk,raw["original"],shifted,ev["original"])
    if a=="H0":history=read(c.dest(943,m,s,"B")/"summary.json")["dev_eval"]
    result=dict(model=m,seed=s,arm=a,info=info,history=history,metrics=report,inputs=z["eval_ids"],
        costs={k:dict(n=len(y),input=sum(map(len,ev[k])),output=sum(map(len,y))) for k,y in raw.items()},
        seconds=z["seconds"],peak=z["peak"],prior=bool(prior))
    for display,cols in report.items():
        print(a,display,{k:round(100*np.mean(cols[k]),2) for k in ("direct","reconciled","method0","method1","key0","key1")},flush=True)
    c.certify(folder,c.dest(959,m,s,a),result,job)

def pre(m,s="94301"):
    b,prompts,info,weights,par,prior,sig=context(m,s,"H0")
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    other=x.oldbook(b);base=read(par/"sealed.json")
    for j in range(5):
        a0,a1,key=x.paired_stage(b,other,s,j)
        assert hx(l.tokenize(tk,a0))==base["steps"][j]
        train=l.tokenize(tk,a1)
        print(m,j,len(train),max(len(ids)+len(t) for batch in train for k,ids,t,w in batch),flush=True)
    ev=eval_inputs(tk,b,prompts,other)
    assert prior[1]["ids"]==hx(ev["panel"])
    a=read(prior[0]/"generations.json")
    gen=dict(F=a[::4],E0=a[1::4],E1=a[1::4],C=a[2::4])
    z=x.grades(b,prompts,info,gen,tk)
    g=v.score(tk,a,b,info)
    for j,k in enumerate(["F","E0","C"]):
        assert z[k]["direct"]==g["exact"][:,j].tolist()
        assert np.all(g["aligned_exact"][:,j]<=np.asarray(z[k]["reconciled"]))
    print("passed",m,{k:max(map(len,seqs)) for k,seqs in ev.items()},flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
