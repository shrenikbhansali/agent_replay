"""Greedy response to a stateful edit with a historical previous call."""
import sqlite3,sys,os,time
from pathlib import Path
from collections import Counter
import numpy as np
import follow972 as f
import rehearse957 as h
from follow972 import ROOT,c,p,v,read,hx,sha,CAP
from revise945 import l,br,put,parse

def weights(m,s,a):
    if "_" not in a:return v.bundle(m,s,a)
    source=957
    _,_,_,sig=h.context(m,s,a)
    cert=c.dest(source,m,s,a)/"checked.json";z=read(cert)
    folder=c.folder(source,m,s,a,z["gpu"])
    seal=folder/"sealed.json";wt=folder/"adapter.safetensors"
    assert z["sealed"]==sha(seal) and z["summary"]==sha(cert.with_name("summary.json"))
    q=read(seal)
    assert q["sig"]==sig and q["job"]==z["gpu"] and q["hashes"]==h.assets(folder)
    return wt,[cert,seal]

def context(m,s,a):
    h.register(m)
    assert m in l.MODELS and 94301<=int(s)<=94303
    if a=="Cold":assert s=="94301"
    w,files=weights(m,s,a)
    bundle=f.checked()
    pins=c.pins([*v.files(m),Path(__file__),Path(h.__file__),Path(f.__file__),f.DOC,f.MANIFEST,*files]+([w] if w else []))
    return bundle,w,dict(files=pins,model=m,seed=s,arm=a)

def analyze(bundle,gens,tk):
    b,s,records,prompts,lookup=bundle
    assert len(gens)==len(prompts)
    rows=[];bridge=[]
    n=len(s["events"])
    labels={q["index"]:q["field"] for q in s["selected"]}
    for i,rec in enumerate(records):
        key=labels.get(i) if i<n else s["selected"][i-n]["field"]
        table={}
        for view,idx in lookup[i].items():
            response=l.answer(tk,gens[idx],cap=CAP)
            proposal=parse(response)
            g=f.grade(b,rec,view,proposal,key)
            # Presence is pre-translation even if L rejected an additional unknown key.
            if key is not None:
                fields=proposal[1]
                g["present"]=int(fields is not None and rec[1]["args"][key] in fields.values())
            g["stopped"]=int(response["stopped"])
            table[view]=g
        rows.append(table)
    for j,z in enumerate(s["selected"]):
        t=z["index"]
        assert lookup[t]["F"]==lookup[j+n]["F"]
        r={}
        for view in f.VIEWS:
            y=rows[t][view];q=rows[j+n][view]
            keys=("slot","aligned_slot","present","exact","reconciled","carry","method","edited")
            a={k:int(y[k] and q[k]) for k in keys}
            # Correct raw key does not require all other keys to be translatable.
            assert a["exact"]<=a["slot"]<=a["present"]
            assert a["exact"]<=a["reconciled"]<=a["aligned_slot"]
            if view=="F":assert a["exact"]==a["slot"]==a["reconciled"]==a["aligned_slot"]==0
            r[view]=a
        bridge.append(r)
    groups=dict(all=rows[:n],recorded=[rows[q["index"]] for q in s["selected"]],alternate=rows[n:],joint=bridge)
    scores={}
    for key,y in groups.items():
        names=set.intersection(*(set(row["F"]) for row in y))
        scores[key]={view:{k:sum(row[view][k] for row in y) for k in sorted(names)} for view in f.VIEWS}
        print(key,len(y),{v:scores[key][v]["exact"] for v in f.VIEWS},flush=True)
    return dict(n={k:len(v) for k,v in groups.items()},scores=scores,rows=groups)

def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    bundle,w,sig=context(m,s,a)
    assert not c.dest(972,m,s,a).exists()
    folder=c.folder(972,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    inputs=l.inputs(engine.tok,bundle[3])
    assert max(map(len,inputs))+CAP<=4096
    put(folder/"generations.json",l.generate(engine,inputs,cap=CAP))
    assert sig==context(m,s,a)[2]
    put(folder/"sealed.json",dict(sig=sig,job=job,inputs=hx(inputs),peak=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic()-t0,hashes=c.pins([folder/"generations.json",folder/"environment.json"])),True)

def verify(job,m,s,a):
    bundle,w,sig=context(m,s,a)
    folder=c.folder(972,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job
    assert z["hashes"]==c.pins([folder/"generations.json",folder/"environment.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    inputs=l.inputs(tk,bundle[3])
    assert hx(inputs)==z["inputs"] and max(map(len,inputs))+CAP<=4096
    gens=read(folder/"generations.json")
    report=analyze(bundle,gens,tk)
    report.update(model=m,seed=s,arm=a,inputs=sum(map(len,inputs)),outputs=sum(map(len,gens)),ids=z["inputs"],seconds=z["seconds"])
    c.certify(folder,c.dest(972,m,s,a),report,job)

def pre(m,a="B"):
    bundle,w,sig=context(m,"94301",a)
    b,s,records,prompts,lookup=bundle
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    inputs=l.inputs(tk,prompts)
    assert max(map(len,inputs))+CAP<=4096
    examples=[None]*len(inputs)
    for rec,d in zip(records,lookup,strict=True):
        prev,x,after,ev=rec
        for view,idx in d.items():
            version="0" if view=="L" else ev["ver"]
            correct=v.shift(x,b["books"][version])["call"]
            if examples[idx] is None:examples[idx]=correct
            else:assert view=="F" and examples[idx]!=correct
    ids=tk(examples,add_special_tokens=False).input_ids
    assert max(map(len,ids))<CAP
    report=analyze(bundle,[k+[tk.eos_token_id] for k in ids],tk)
    for name,views in report["scores"].items():
        for label,metrics in views.items():
            assert metrics["exact"]==(0 if name in ["alternate","joint"] and label=="F" else report["n"][name])
    print("passed",m,a,len(inputs),max(map(len,inputs)),max(map(len,ids)),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
