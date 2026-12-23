"""Unseen interface transfer at 267 action points on the 48 BFCL dev scripts."""
import sqlite3
import sys,time,os,re
from pathlib import Path
from copy import deepcopy
from functools import lru_cache
import numpy as np
import bf940 as env
import bridge940 as br
from bridge940 import c,l,ap,ROOT,read,put,sha,hx
DOC=ROOT/"notes/940_pre.md"
CAP=128
VIEWS="NFS"
FIELDS=["success","exact","method","keys","dispatched","method_success","state","response",
        "format","old","stopped","nonempty","mutation","identity","error_reply"]
HEAD='Respond with ONLY one tool call in the exact format: tool_name {"param": value}\nNo explanations or extra text.'
def desc(doc):
    s=doc["description"].split("Tool description:")[-1].strip()
    s=" ".join(s.split())
    return s if len(s)<=180 else s[:178]+".."

@lru_cache(None)
def menu(domains,v):
    if v=="D":return ""
    assert v in VIEWS
    parts=[]
    for n,(d,doc,_,_) in sorted(env.catalog()[1].items()):
        if d not in domains:continue
        if v=="N":parts.append(n);continue
        q=doc["parameters"]
        keys=[]
        for k,x in sorted(q["properties"].items()):
            keys.append(k+("?" if v=="S" and k not in q["required"] else "")+":"+x["type"])
        parts.append(n+"("+", ".join(keys)+")"+(" — "+desc(doc) if v=="S" else ""))
    return "Available tools:"+(" (? means optional)" if v=="S" else "")+"\n"+"\n".join(parts)

def request(domains,v,past,current,heads=HEAD,archive=""):
    parts=[heads,menu(tuple(domains),v),archive]
    if past:parts.append("Earlier turns:\n"+"\n".join(past))
    parts.append(current)
    return "\n\n".join(x for x in parts if x)

def obs(call,response):
    return "Call: "+call+"\nResult: "+env.dump(response)

def ids(tk,rows):
    prompts=[request(*r) for r in rows]
    seqs=l.inputs(tk,prompts)
    discard=[]
    for i,(s,r) in enumerate(zip(seqs,rows,strict=True)):
        if len(s)+CAP<=4096:continue
        dom,v,past,cur,*other=r
        for j in range(1,len(past)+1):
            s=l.inputs(tk,[request(dom,v,past[j:],cur,*other)])[0]
            if len(s)+CAP<=4096:break
        if len(s)+CAP>4096:raise ValueError(("long current",len(s)))
        discard.append([i,j])
        seqs[i]=s
    return seqs,discard

def design(tasks):
    rows=[]
    for task in tasks:
        past=()
        ref=env.reference_run(task)
        for turn,goal in zip(task["turns"],ref,strict=True):
            current="Request: "+turn
            for event in goal:
                assert event["ok"]
                for view in VIEWS:
                    rows.append((tuple(task["domains"]),view,past,current))
                current+="\n"+obs(event["call"],event["response"])
            past=(*past,current)
    assert len(rows)==267*len(VIEWS)
    return rows

def decode(tk,y):
    z=l.answer(tk,y,CAP)
    call=env.parse(z["text"]) if z["stopped"] and not z["special"] else None
    return call, bool(z["stopped"])

def grade(tk,gen,tasks,old):
    out=[];ids=[];k=0
    for task in tasks:
        w=env.World(task["domains"],task["state"])
        for i,steps in enumerate(task["steps"]):
            for j,text in enumerate(steps):
                copy=deepcopy(w)
                gt=env.reference(text)
                old_state=w.public()
                ran,reply=w.act(gt)
                assert ran
                state=w.public()
                ids.append([task["id"],i,j,gt[0]])
                for v in VIEWS:
                    trial=deepcopy(copy)
                    y=gen[k];k+=1
                    call,stopped=decode(tk,y)
                    ok,ans=trial.act(call)
                    method=bool(call and call[0]==gt[0])
                    keys=method and set(call[1])==set(gt[1])
                    exact=method and env.dump(gt[1])==env.dump(call[1])
                    match=ok and state==trial.public()
                    obs_ok=ok and ans==reply
                    success=match and obs_ok
                    if exact:assert success
                    out.append([success,exact,method,keys,ok,method and success,match,obs_ok,
                                bool(call and call[0]!="DONE"),bool(call and call[0] in old),stopped,
                                bool(gt[1]),old_state!=state,j==0,"error" in str(reply).lower()])
    assert k==len(gen)==len(out)
    value=np.array(out,dtype=int).reshape(-1,len(VIEWS),len(FIELDS))
    return {f:value[:,:,i] for i,f in enumerate(FIELDS)},ids

def context(m,seed,arm):
    weights,parents=br.bundle(m,seed,arm)
    tasks=env.development()
    rows=design(tasks)
    old=ap.build_apigen_stream()["tools"]
    files=[*parents,*br.files(m),Path(__file__),Path(env.__file__),Path(env.fetchbfcl.__file__),env.SPLIT,DOC]
    sig=dict(files=c.pins(files),tasks=hx(tasks),rows=hx(rows),old=hx(old),wheel=env.fetchbfcl.DIGEST,
             model=m,seed=str(seed),arm=arm)
    return weights,tasks,rows,old,sig

def run(m,seed,arm):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    w,tasks,rows,old,sig=context(m,seed,arm)
    assert not c.dest(940,m,seed,arm).exists()
    d=c.folder(940,m,seed,arm,job);d.mkdir(exist_ok=False)
    r=br.init(m,seed,d,w)
    seqs,drops=ids(r.tok,rows)
    put(d/"generations.json",l.generate(r,seqs,cap=CAP))
    assert context(m,seed,arm)[-1]==sig
    put(d/"sealed.json",dict(job=job,sig=sig,ids=hx(seqs),drops=drops,
        hashes=c.pins([d/"generations.json",d/"environment.json"]),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,arm):
    w,tasks,rows,old,sig=context(m,seed,arm)
    d=c.folder(940,m,seed,arm,job);z=read(d/"sealed.json")
    assert z["sig"]==sig and z["job"]==job
    assert z["hashes"]==c.pins([d/"generations.json",d/"environment.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    seqs,drops=ids(tk,rows)
    assert z["ids"]==hx(seqs) and z["drops"]==drops
    gen=read(d/"generations.json")
    g,positions=grade(tk,gen,tasks,set(old))
    summary=dict(model=m,seed=seed,arm=arm,positions=positions,
            grades={k:x.tolist() for k,x in g.items()},inputs=sum(map(len,seqs)),
            outputs=sum(map(len,gen)),drops=len(drops),seconds=z["seconds"])
    summary["levels"]={}
    for name,mask in [("all",np.ones(len(positions),bool))]+[(k,g[k][:,0]>0) for k in ("mutation","identity","nonempty")]:
        a={k:{v:round(100*s,4) for v,s in zip(VIEWS,x[mask].mean(0))} for k,x in g.items()}
        a["n"]=int(mask.sum())
        print(name,a["n"],"success",a["success"],"exact",a["exact"],flush=True)
        summary["levels"][name]=a
    c.certify(d,c.dest(940,m,seed,arm),summary,job)

def pre(*models):
    tasks=env.development();rows=design(tasks)
    print("rows",len(rows),max(map(lambda r:len(request(*r)),rows)))
    for m in models:
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        seqs,drops=ids(tk,rows)
        out=[c.encode(tk,env.render(env.reference(text)))+[tk.eos_token_id] for t in tasks
            for a in t["steps"] for text in a for v in VIEWS]
        g,positions=grade(tk,out,tasks,set())
        assert g["success"].all() and g["exact"].all()
        print(m,"max in",max(map(len,seqs)),"max out",max(map(len,out)),"dropped",len(drops),flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

