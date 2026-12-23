"""Establish native dialogue collection and evaluation after balanced acquisition."""
import sqlite3
import os,time,sys
from functools import lru_cache
from pathlib import Path
from collections import Counter
import numpy as np
import dialog942 as data
import bridge940 as br
from bridge940 import c,l,ap,ROOT,read,put,sha,hx
DOC=ROOT/"notes/943_pre.md"
CAP=160
HEAD=('Respond with ONLY one tool call in the exact format: Domain.Method {"param":"value"}\n'
      'Predict the next service call in this dialogue. All argument values must be strings. '
      'Use an empty object if no arguments are needed. No explanations or extra text.')
def history(x):return "\n".join((s.capitalize()+": "+t) for s,t in x["history"])

def retrieval(b,x,stage):
    src=[e for e in b["archive"] if e["at"]<=stage and e["dialogue"]!=x["dialogue"]]
    if len(src)<2:raise ValueError("few examples")
    q=b["words"][x["key"]]
    def sort(e):
        z=b["words"][e["key"]]
        return -len(q&z)/max(1,len(q|z)),e["key"]
    return sorted(src,key=sort)[:2]

def declarations(b,stage,book):
    items=[]
    for n,d in book.items():
        if b["release"][d["service"]]>stage:continue
        opts=[v+("" if k in d["required"] else "?") for k,v in d["fields"].items()]
        items.append(d["action"]+"("+", ".join(sorted(opts))+") — "+d["desc"])
    return "Available methods (? marks optional fields):\n"+"\n".join(sorted(items))

def context_display(b,x,stage):
    return "Examples:\n"+"\n\n".join(history(e)+"\nCall: "+e["call"] for e in retrieval(b,x,stage))

def prompt(b,x,view,stage=4):
    assert view in l.VIEWS and x["at"]<=stage
    parts=[HEAD]
    if view in "FL":parts.append(b["menus"][stage])
    if view in "RL":parts.append(context_display(b,x,stage))
    parts.append("Dialogue:\n"+history(x))
    return "\n\n".join(parts)

def benchmark(seed):
    b=data.verified()
    services=sorted(data.SERVICES,key=lambda s:hx(["943release",s,int(seed)]))
    b["release"]={s:j//2 for j,s in enumerate(services)}
    b["words"]={}
    for group in ("archive","teach","wave1","wave2","dev_eval"):
        for x in b[group]:
            x["at"]=b["release"][x["service"]]
            b["words"][x["key"]]=frozenset(ap.tok_words(history(x)))
    b["menus"]=[declarations(b,st,b["books"]["0"]) for st in range(5)]
    return b

def stage(b,seed,st):
    new=[x for x in b["teach"] if x["at"]==st]
    new.sort(key=lambda x:hx(["train943",int(seed),st,x["key"]]))
    old=[x for x in b["archive"] if x["at"]<st]
    earlier=[]
    if st:
        while len(earlier)<len(new)+1:
            salt=len(earlier)
            earlier+=sorted(old,key=lambda x:hx(["review943",int(seed),st,salt,x["key"]]))
    chunk=2 if st else 4
    steps=[]
    for i in range(0,len(new),chunk):
        records=new[i:i+chunk]+earlier[i:i+chunk]
        steps.append([(x["key"]+"_"+v,prompt(b,x,v,st),x["call"],.25) for x in records for v in l.VIEWS])
    return steps

def panels(tk,b):
    result={}
    for group in ("wave1","dev_eval"):
        rows=[prompt(b,x,v) for x in b[group] for v in l.VIEWS]
        result[group]=l.inputs(tk,rows)
        assert max(map(len,result[group]))+CAP<=4096
    return result

def files(m):
    return [*br.files(m),Path(__file__),DOC,Path(data.__file__),data.OUT/"checked.json",data.OUT/"stream.json"]

def context(m,seed):
    assert m in l.MODELS and 94301<=int(seed)<94400
    b=benchmark(seed)
    return b,dict(files=c.pins(files(m)),release=b["release"],model=m,seed=str(seed))

def location(m,seed,job):return c.folder(943,m,seed,"B",job)
def verified(m,seed):
    q=c.dest(943,m,seed,"B")/"checked.json";cert=read(q)
    d=location(m,seed,cert["gpu"])
    assert cert["sealed"]==sha(d/"sealed.json") and cert["summary"]==sha(q.with_name("summary.json"))
    z=read(d/"sealed.json")
    assert z["job"]==cert["gpu"] and z["sig"]==context(m,seed)[1]
    assert z["hashes"]==c.pins([d/"parent.safetensors",d/"generations.json",d/"environment.json"])
    return d,q

def run(m,seed):
    import torch
    job=os.environ["SLURM_JOB_ID"]
    t0=time.monotonic()
    b,sig=context(m,seed)
    assert not c.dest(943,m,seed,"B").exists()
    d=location(m,seed,job);d.mkdir(exist_ok=False)
    r=l.init(m,seed,d)
    bills=[];steps=[]
    for st in range(5):
        rows=l.tokenize(r.tok,stage(b,seed,st))
        steps.append(hx(rows))
        bills.append(l.train(r,rows))
        print("stage",st,"steps",len(rows),"loss",np.mean(bills[-1]["loss"]),"seconds",round(time.monotonic()-t0,2),flush=True)
    ap.core.save(r,d/"parent.safetensors")
    inputs=panels(r.tok,b)
    gens={}
    for k,p in inputs.items():
        gens[k]=l.generate(r,p,cap=CAP)
        print("panel",k,len(p),"seconds",round(time.monotonic()-t0,2),flush=True)
    put(d/"generations.json",gens)
    assert sig==context(m,seed)[1]
    put(d/"sealed.json",dict(sig=sig,job=job,bills=bills,steps=steps,eval_inputs=hx(inputs),
        hashes=c.pins([d/"parent.safetensors",d/"environment.json",d/"generations.json"]),
        elapsed=time.monotonic()-t0,peak_memory=torch.cuda.max_memory_allocated()),True)

def scores(tk,gens,items,seqs):
    g=l.grade(tk,gens,items,cap=CAP)
    levels=l.report(g,items)
    for k,mask in [("first",[x["first"] for x in items]),("multi",[len(x["args"])>1 for x in items])]:
        levels[k]=l.report({n:v[np.asarray(mask,bool)] for n,v in g.items()},[{}]*sum(mask))["all"]
    return dict(levels=levels,grades={name:x.tolist() for name,x in g.items()},
                inputs=sum(map(len,seqs)),outputs=sum(map(len,gens)))

def verify(job,m,seed):
    b,sig=context(m,seed)
    d=location(m,seed,job)
    z=read(d/"sealed.json")
    assert z["job"]==job and z["sig"]==sig
    assert z["hashes"]==c.pins([d/"parent.safetensors",d/"environment.json",d/"generations.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    for st in range(5):
        rows=l.tokenize(tk,stage(b,seed,st))
        assert z["steps"][st]==hx(rows)
        l.checkbill(z["bills"][st],rows)
    inputs=panels(tk,b)
    assert z["eval_inputs"]==hx(inputs)
    gens=read(d/"generations.json")
    result=dict(model=m,seed=seed,release=sig["release"],steps=sum(k["steps"] for k in z["bills"]),elapsed=z["elapsed"])
    for k,seqs in inputs.items():
        g=result[k]=scores(tk,gens[k],b[k],seqs)
        print(k,g["levels"]["all"]["strict"],flush=True)
        if k=="wave1":
            y=np.asarray(g["grades"]["strict"],int)
            covered=y.sum(1)>0
            result["support"]=dict(accepted=int(y.sum()),covered=int(covered.sum()),
                      by_action=dict(Counter(x["action"] for x,t in zip(b[k],covered) if t)),
                      movable=int((y[:,0]*y[:,3]!=y[:,1]*y[:,2]).sum()))
    c.certify(d,c.dest(943,m,seed,"B"),result,job)

def pre(seed,*models):
    b=benchmark(seed)
    raw=[stage(b,seed,st) for st in range(5)]
    print("steps",list(map(len,raw)),flush=True)
    for m in models:
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        for rows in raw:
            train=l.tokenize(tk,rows)
            assert all(len(y)<=CAP for step in train for i,p,y,v in step)
        inputs=panels(tk,b)
        for k,v in inputs.items():
            ref=[c.encode(tk,x["call"])+[tk.eos_token_id] for x in b[k]]
            g=l.grade(tk,ref,b[k],views="D",cap=CAP)
            assert g["strict"].all()
            checked=scores(tk,[r for r in ref for _ in l.VIEWS],b[k],v)
            assert all(q["strict"]["D"]==100 for q in checked["levels"].values())
            print(m,k,"max",max(map(len,v)),max(map(len,ref)),"input tokens",sum(map(len,v)),flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

