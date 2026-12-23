"""Collect trajectories on two addressed cases with independent orders."""
import os,sys,time,sqlite3
from pathlib import Path
import numpy as np
import parent991 as p
import cases1043 as d
from parent991 import c,br,l,q,ROOT,hx,read,put,sha,CAP,parse,ap

def context(m,s,a):
    assert a=="B"
    docs,folder,proof=p.verified(m,s)
    parent=folder/"parent.safetensors"
    sets=d.checked()
    assert {v["x"]["key"] for v in sets["practice"]}=={x["key"] for x in docs["practice"]}
    files={**d.pins(),**c.pins([Path(__file__),d.MANIFEST,*p.files(m),*proof,parent])}
    return sets,parent,dict(model=m,seed=s,arm=a,files=files)
def encode(tk,xs,fifth=True):
    modes=d.ORDER+([(None,None)] if fifth else [])
    texts=[d.prompt(rec,*case) for rec in xs for case in modes]
    vocab=l.inputs(tk,texts)
    assert len(texts)==len(vocab)==len(xs)*len(modes) and len(set(texts))==len(texts)
    assert max(map(len,vocab))+CAP<=4096
    if fifth:
        orig=l.inputs(tk,[d.data.prompt(t["x"]) for t in xs])
        assert orig==vocab[4::5]
    return vocab,dict(inputs=hx(vocab),prompts=hx(texts),ids=hx([t["x"]["key"] for t in xs]),
                n=len(vocab),length=max(map(len,vocab)),inp=sum(map(len,vocab)))

def grade(tk,xs,gens,fifth=True):
    g=[];n=5 if fifth else 4
    assert len(gens)==n*len(xs)
    for i,rec in enumerate(xs):
        chunk=[]
        for j in range(n):
            out=gens[i*n+j]
            status=l.answer(tk,out,cap=CAP)
            prop=parse(status)
            stats=d.grade(rec,prop)
            assert not stats["exact"] or (status["stopped"] and not status["special"] and not stats["copied"])
            if stats["exact"]:assert prop[0]==d.data.method(rec["x"]["service"],"H") and prop[1]
            chunk.append(dict(**stats,stopped=int(status["stopped"])))
        g.append(chunk)
    values={k:[[t[k] for t in v] for v in g] for k in g[0][0]}
    return dict(values=values,ids=[x["x"]["key"] for x in xs],expo=[bool(d.eligible(x["x"],x["y"])) for x in xs],
                groups=[x["pair"] for x in xs],sort=[d.sorted_index(x) for x in xs],out=sum(map(len,gens)))

def assets(folder):
    return c.pins([folder/f for f in ["environment.json","generations.json"]])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    sets,w,sig=context(m,s,a)
    assert not c.dest(1043,m,s,a).exists()
    folder=c.folder(1043,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w);tk=q.r.CachedSize(engine.tok)
    details={};gens={}
    for k,xs in sets.items():
        seq,details[k]=encode(tk,xs,k!="practice")
        gens[k]=l.generate(engine,seq,cap=CAP)
        print(m,k,len(seq),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
          seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    sets,w,sig=context(m,s,a)
    folder=c.folder(1043,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m));gens=read(folder/"generations.json")
    assert set(gens)==set(sets)==set(z["details"])
    data={}
    for k,xs in sets.items():
        rows,details=encode(tk,xs,k!="practice")
        assert details==z["details"][k]
        data[k]=grade(tk,xs,gens[k],k!="practice")
        v=data[k]["values"]
        print(m,k,"exact",np.mean(v["exact"],0),"copied",np.mean(v["copied"],0),flush=True)
    c.certify(folder,c.dest(1043,m,s,a),dict(model=m,seed=s,arm=a,details=z["details"],panels=data,
          seconds=z["seconds"],peak=z["peak"]),job)
def verified(m,s):
    sets,w,sig=context(m,s,"B")
    dest=c.dest(1043,m,s,"B")
    cert=read(dest/"checked.json")
    folder=c.folder(1043,m,s,"B",cert["gpu"])
    z=read(folder/"sealed.json")
    assert cert["summary"]==sha(dest/"summary.json") and cert["sealed"]==sha(folder/"sealed.json")
    assert z["sig"]==sig and z["hashes"]==assets(folder) and z["job"]==cert["gpu"]
    extra=c.pins([dest/"checked.json",dest/"summary.json",folder/"sealed.json",folder/"generations.json"])
    return sets,w,folder,{**sig["files"],**extra}

def pre(m,s="99101"):
    sets,w,sig=context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for k,xs in sets.items():
        seq,z=encode(tk,xs,k!="practice")
        answers=[d.data.form(t["x"]["service"],d.data.teacher(t["x"]),"H") for t in xs]
        gens=[row+[tk.eos_token_id] for row in tk(answers,add_special_tokens=False).input_ids]
        assert max(map(len,gens))<CAP
        out=grade(tk,xs,[row for row in gens for _ in range(4 if k=="practice" else 5)],k!="practice")
        assert np.mean(out["values"]["exact"])==1 and np.sum(out["values"]["copied"])==0
        wrong=grade(tk,xs,[gens[i^1] for i in range(len(gens)) for _ in range(4)],False)
        assert (np.array(wrong["values"]["exact"])+np.array(wrong["values"]["partner"])==1).all()
        print(m,k,z["n"],z["inp"],z["length"],sum(out["expo"]),flush=True)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
