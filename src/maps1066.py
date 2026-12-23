"""Learn GetMap and score greedy export edits in the actual MapServer WMS implementation."""
import sqlite3,sys,os,time,itertools
from collections import Counter
from pathlib import Path
import numpy as np
import rehearse957 as old
from rehearse957 import br,c,l,ap,read,put,ROOT,hx,sha,parse,q
import atlas1066 as d
import serve1066 as server
DOC=d.DOC
CAP=128
TASK="91e77a7810b6e62699035fbb36ecb59297d62f5836140ae4ebb49e3c6a63b7ef"
ARMS=("Cold","Matched","Mixed")
PANELS=("practice","Single","Dual","Alias")
def files(m):
    old.register(m)
    assert sha(d.OUT)==TASK
    return {**d.pins(),**c.pins([Path(__file__),d.OUT,server.HERE,Path(old.__file__),Path(q.r.__file__),
          ROOT/"src/wide956.py",ROOT/"src/inspect708.py",*br.files(m)])}
def context(m,s,a):
    base=files(m)
    assert m in ("o37","gr8","olmo7","olmo13","ms24","o332","phi14") and a in ARMS and 106601<=int(s)<=106609
    task,ref=d.checked()
    return task,ref,dict(files=base,model=m,seed=s,arm=a)
def training(tk,task,s,a):
    if a=="Cold":return []
    order=sorted(task["teach"],key=lambda x:hx(["1066teach",x["key"],s]))
    cells=((0,0),(1,1)) if a=="Matched" else d.MAIN
    out=[]
    for j,x in enumerate(order):
        if j%4==0:out.append([])
        for cur,prev in cells:
            key=x["key"]+"_"+str(cur)+str(prev)
            out[-1].append((key,d.prompt(x,0,cur,prev),d.form(d.intended(x,0,cur)),1/len(cells)))
    rows=l.tokenize(tk,out)
    assert l.summarize(rows)["mass"]==128 and len(rows)==32
    for step in rows:
        for k,pi,response,mass in step:
            assert len(response)<=CAP
            state=l.answer(tk,response,cap=CAP)
            op,v=parse(state)
            assert op=="GetMap" and d.valid(v)
    return rows
def encode(tk,task,panels=PANELS):
    ids={};meta={}
    for k in panels:
        seq=d.sequence(task,k)
        text=[d.prompt(*t) for t in seq]
        assert len(text)==len(set(text))
        rows=l.inputs(tk,text)
        assert max(map(len,rows))+CAP<=4096 and len(rows)==len(set(map(tuple,rows)))==len(seq)
        # Swapping previous displays in an AA/BB pair on the same question preserves token histograms.
        if k!="Alias":
            for j in range(0,len(rows),4):
                assert Counter(rows[j]+rows[j+3])==Counter(rows[j+1]+rows[j+2])
        ids[k]=rows
        meta[k]=dict(inputs=hx(rows),prompts=hx(text),n=len(rows),total=sum(map(len,rows)),largest=max(map(len,rows)))
    return ids,meta
def assets(folder,trained=True):
    return c.pins([folder/k for k in (["adapter.safetensors"] if trained else [])+["environment.json","generations.json"]])
def valid(tk,ids):
    z=l.answer(tk,ids,cap=CAP)
    action,v=parse(z)
    if action!="GetMap" or not d.valid(v):return None
    return v
def collect(tk,task,ref,ids,raw):
    assert ids.keys()==raw.keys() and all(len(ids[k])==len(v) for k,v in raw.items())
    decoded={k:[valid(tk,y) for y in seq] for k,seq in raw.items()}
    panels,rendered=server.calculate(task,ref,decoded)
    for k,t in panels.items():
        t.update(outputs=hx(raw[k]),out=sum(map(len,raw[k])),cap=sum(len(y)==CAP for y in raw[k]))
        metrics={nm:sum(map(sum,x)) for nm,x in t["grades"].items()}
        print(k,len(ids[k]),{nm:metrics[nm] for nm in ("valid","exact","pixel","weak","wrong_nonempty","other_pixel")},flush=True)
    return panels,rendered
def register(folder,study,job,m,s,a,body,rendered):
    path=folder/"executed_"+os.environ["SLURM_JOB_ID"]+".json"
    put(path,rendered)
    tx=c.pins([path])
    assert len(rendered)==len({t for k,info in body["panels"].items() for t in info["transactions"] if t})
    c.certify(folder,c.dest(study,m,s,a),dict(model=m,seed=s,arm=a,calls=len(rendered),executed=tx,**body),
              job,dict(executed=tx))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,ref,sig=context(m,s,a)
    assert not c.dest(1066,m,s,a).exists()
    folder=c.folder(1066,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,None)
    tk=q.r.CachedSize(engine.tok);rows=training(tk,task,s,a)
    bill=l.train(engine,rows) if rows else {}
    if rows:ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print(m,s,a,l.summarize(rows),round(t1-t0,1),flush=True)
    ids,meta=encode(tk,task)
    raw={}
    for k,t in ids.items():
        raw[k]=l.generate(engine,t,cap=CAP)
        print("completed",k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",raw)
    assert sig["files"]==files(m)
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),design=meta,bill=bill,hashes=assets(folder,bool(rows)),
            seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,ref,sig=context(m,s,a)
    folder=c.folder(1066,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder,a!="Cold")
    tk=q.r.CachedSize(c.get_tokenizer(m));rows=training(tk,task,s,a)
    assert z["steps"]==hx(rows)
    if rows:l.checkbill(z["bill"],rows)
    else:assert z["bill"]=={}
    ids,meta=encode(tk,task);assert z["design"]==meta
    raw=read(folder/"generations.json")
    table,rendered=collect(tk,task,ref,ids,raw)
    register(folder,1066,job,m,s,a,dict(design=meta,panels=table,train=z["train"],seconds=z["seconds"],
        peak=z["peak"],cost=l.summarize(rows),padded=z["bill"].get("padded",0)),rendered)
def pre(m,s="106601"):
    task,ref,sig=context(m,s,"Matched")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for a in ARMS:
        rows=training(tk,task,s,a)
        print(m,s,a,l.summarize(rows),flush=True)
    ids,meta=encode(tk,task)
    for k,design in meta.items():print(k,design,flush=True)
    # End-to-end small positive and negative tokenizer and native server probes.
    sample={k:xs[:2] for k,xs in task.items()}
    batch,_=encode(tk,sample)
    for correct in (True,False):
        raw={}
        for k in batch:
            step=[]
            for i,(x,w,cur,prev) in enumerate(d.sequence(sample,k)):
                step.append((k+str(i),d.prompt(x,w,cur,prev),d.form(d.intended(x,w,cur if correct else prev)),1.))
            raw[k]=[row[2] for row in l.tokenize(tk,[step])[0]]
        table,renders=collect(tk,sample,ref,batch,raw)
        for k,doc in table.items():
            assert sum(map(sum,doc["grades"]["pixel"]))==(len(batch[k]) if correct else len(batch[k])//2)
    print("passed",m,s,len(renders),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
