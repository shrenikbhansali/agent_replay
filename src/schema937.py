"""Development diagnostics for name, field and value recovery on the 921 parents."""
import sqlite3
import json, sys, time, os
from pathlib import Path
import numpy as np
import cx937 as c
from cx937 import ROOT,ap,sha,read,put,hx

MODELS=("olmo7",)
MODES=("D","N","K","F","V","W","P","A")
FIELDS=("joint","method","valid","strict","keyset","bag","stopped","legacy","mapok")
ADAPTERS={"0":"parent.safetensors","T2":"T2.safetensors","U2":"U2.safetensors"}

def render(b,x,v):
    if v=="D":return ap.render_prompt(x["q"],3,v,b)
    d=ap.render_prompt(x["q"],3,"D",b)
    head,q=d.split("\n\nRequest: ",1)
    assert q==x["q"]
    names=sorted(b["tools"]); parts=[]
    for i,nm in enumerate(names):
        src=names[(i+11)%len(names)] if v=="P" else nm
        ps=b["pages"][src]["parameters"]
        if v=="N":parts.append(nm);continue
        ks=sorted(x["args"] if v=="A" and nm==x["action"] else ps)
        terms=[]
        for k in ks:
            key=("v2_" if v=="V" else "")+k
            if v in ("F","V","W"):key+=":"+ps[k].get("type","any")
            terms.append(key)
        parts.append(nm+"("+", ".join(terms)+")")
    if v in ("V","W"):
        head+="\nUse today's argument names exactly as listed, even if earlier versions differ."
    return head+"\n\nAvailable tools:\n"+"\n".join(parts)+"\n\nRequest: "+q

def truth(x,v):
    return dict(x,args={"v2_"+k:a for k,a in x["args"].items()}) if v=="V" else x

def layout(b):
    ev=b["dev_eval"]
    cells={}
    for v in MODES:
        ps=[render(b,x,v) for x in ev]
        if v=="F":assert ps==[ap.render_prompt(x['q'],3,v,b) for x in ev]
        if v not in ("P","A"):cells[v+"_free"]=[(s,"") for s in ps]
        cells[v+"_tool"]=[(s,x["action"]) for s,x in zip(ps,ev,strict=True)]
    return cells

def context(m,seed,arm):
    assert m in MODELS and arm in ("B","X1","Y1")
    b=ap.build_apigen_stream()
    d,proof=c.load921(m,seed,arm)
    cells=layout(b)
    files=[Path(__file__),ROOT/"notes/937_pre.md",*c.basefiles(m),proof,d/"sealed.json",*[d/k for k in ADAPTERS.values()]]
    sig=dict(files=c.pins(files),data=hx(b),layout=hx(cells),model=m,seed=str(seed),arm=arm)
    return b,cells,d,sig

def tokenize(tk,b,cells):
    batches={}
    for name,records in cells.items():
        v=name.split("_")[0]
        z=c.prep(tk,records)
        batches[name]=z
        if name.endswith("_tool"):
            for i,((prompt,prefix),x) in enumerate(zip(records,b["dev_eval"],strict=True)):
                full=c.chat(tk,prompt)+prefix+" "+ap.dump_json(truth(x,v)["args"])
                assert c.encode(tk,full)[:len(z[i])]==z[i],(i,prefix)
    return batches

def score(tk,b,records,gens,name):
    v=name.split("_")[0]
    out=[]
    for x,(_,prefix),y in zip(b["dev_eval"],records,gens,strict=True):
        p=c.unpack(tk,prefix,y)
        z,nm,u=c.assessed(p,truth(x,v))
        ok=nm==x["action"] and u is not None
        z["legacy"]=int(ok and v=="V" and any(k in b["pages"][nm]["parameters"] for k in u))
        z["mapok"]=int(ok and v=="V" and len(u)==len(x["args"]) and
                 ap.dump_json({k.removeprefix("v2_"):a for k,a in u.items()})==ap.dump_json(x["args"]))
        out.append([z[k] for k in FIELDS])
    return np.asarray(out,dtype=np.int64)

def run(m,seed,arm):
    import torch
    job=os.environ["SLURM_JOB_ID"]
    st=time.monotonic()
    b,cells,parent,sig=context(m,seed,arm)
    d=c.folder(937,m,seed,arm,job)
    d.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    r=ap.t.actor(m,d,int(seed),1e-4)
    seqs=tokenize(r.tok,b,cells)
    print("cells",len(seqs),max(len(row) for seq in seqs.values() for row in seq),flush=True)
    for tag,fn in ADAPTERS.items():
        ap.core.loadweights(r,parent/fn)
        gens={}
        for name,rows in seqs.items():
            gens[name]=c.greedy(r,rows)
            print("937",tag,name,round(time.monotonic()-st,1),flush=True)
        put(d/(tag+".json"),gens)
    assert sig==context(m,seed,arm)[-1]
    out=c.pins([d/(k+".json") for k in ADAPTERS]+[d/"environment.json"])
    put(d/"sealed.json",dict(job=job,sig=sig,inputs=hx(seqs),outputs=out,
                        seconds=time.monotonic()-st,device=torch.cuda.get_device_name()),True)

def verify(job,m,seed,arm):
    b,cells,parent,sig=context(m,seed,arm)
    d=c.folder(937,m,seed,arm,job);o=c.dest(937,m,seed,arm)
    a=read(d/"sealed.json")
    assert a["sig"]==sig and a["job"]==job
    assert a["outputs"]==c.pins([d/(k+".json") for k in ADAPTERS]+[d/"environment.json"])
    tk=c.get_tokenizer(m)
    seqs=tokenize(tk,b,cells)
    assert hx(seqs)==a["inputs"]
    ev=b["dev_eval"]
    novel=np.array([bool(x["novel_strict"]) for x in ev])
    assert novel.sum()==162 and len(ev)==256
    ref=read(parent/"outputs.json")["raw"];scores={};summary={}
    for tag in ADAPTERS:
        gens=read(d/(tag+".json"));assert set(gens)==set(cells)
        for name,rec in cells.items():
            key=tag+"_"+name
            y=gens[name]
            sc=score(tk,b,rec,y,name);scores[key]=sc.tolist()
            summary[key]={s:{f:round(float(r)*100,4) for f,r in zip(FIELDS,sc[mask].mean(axis=0))}
                       for s,mask in [("all",np.ones_like(novel)),("novel",novel),("seen",~novel)]}
            summary[key].update(inputs=sum(map(len,seqs[name])),outputs=sum(map(len,y)))
            if name in ("D_free","F_free"):
                prev=ref[tag]["DFRL".index(name[0])::4]
                summary[key]["same_text"]=sum(c.unpack(tk,"",g)["text"]==p for g,p in zip(y,prev,strict=True))
                summary[key]["same_joint"]=sum(int(ap.grade_text(p,x)["joint"]==q) for q,p,x in zip(sc[:,0],prev,ev,strict=True))
        print(tag,{v:summary[tag+"_"+v+"_tool"]["novel"]["joint"] for v in MODES},flush=True)
    c.certify(d,o,dict(model=m,seed=seed,arm=arm,summary=summary,fields=FIELDS,scores=scores),job)

if __name__=="__main__":
    if sys.argv[1]=="pre":
        b,cells,parent,sig=context(*sys.argv[2:])
        print(parent,sig["layout"],len(cells),len(b["dev_eval"]))
    elif sys.argv[1]=="run": run(*sys.argv[2:])
    elif sys.argv[1]=="verify": verify(*sys.argv[2:])
    else:raise ValueError(sys.argv[1])

