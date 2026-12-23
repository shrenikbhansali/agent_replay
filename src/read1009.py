"""Probe 1008's unchanged prompts in either direction, loading checked state adapters."""
from pathlib import Path
import os,sys,time,sqlite3
import numpy as np
import compose1008 as t
from compose1008 import c,br,l,ROOT,sha,hx,read,put,CAP,r,d0,p,base,cheap,full,prior
DOC=t.EXT

def split(a):
    panel,source=a.split("_",1)
    assert panel in ("H","R")
    return int(panel=="R"),source
def load(m,s,source):
    if source in t.RULES:return t.get(m,s,source)
    if source.startswith("Val_"):return prior.get(m,s,source[4:])
    if source.startswith("Basic_"):return base.get(m,s,source[6:])
    if source.split("_")[1] in ("Match","Cross","Mix"):return full.get(m,s,source)
    return cheap.get(m,s,source)
def context(m,s,a):
    k,source=split(a)
    assert k==0 or source not in t.RULES
    w,basis=load(m,s,source)
    _,panels,tasks=d0.checked()
    files=[Path(v.__file__) for v in [t,base,cheap,full,prior]]+[Path(__file__),DOC,t.DOC,d0.DOC,d0.MANIFEST,
            *p.files(m),*basis,w]
    return w,panels,tasks,k,dict(model=m,seed=s,arm=a,files={**d0.pins(),**c.pins(files)})
def assets(f):return c.pins([f/"environment.json",f/"generations.json"])
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    w,panels,tasks,k,sig=context(m,s,a)
    assert not c.dest(1009,m,s,a).exists()
    f=c.folder(1009,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,w)
    ids,normal,design,j=t.evaluation(eng.tok,panels,tasks,k)
    print(m,a,len(ids),sum(map(len,ids)),flush=True)
    put(f/"generations.json",l.generate(eng,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,details=j,hashes=assets(f),seconds=time.monotonic()-t0,
                           peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    w,panels,tasks,k,sig=context(m,s,a)
    f=c.folder(1009,m,s,a,job);z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    ids,normal,design,details=t.evaluation(tk,panels,tasks,k)
    assert details==z["details"]
    gens=read(f/"generations.json");assert len(gens)==len(ids)
    result=t.analyze(normal,design,[r.parse(l.answer(tk,x,cap=CAP)) for x in gens],k)
    result.update(model=m,seed=s,arm=a,details=details,seconds=z["seconds"],peak=z["peak"],
             inputs=sum(map(len,ids)),outputs=sum(map(len,gens)))
    print(m,a,np.array(result["matrix"])[:,:,:,0].min(2).mean(0),flush=True)
    c.certify(f,c.dest(1009,m,s,a),result,job)
if __name__=="__main__":{"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
