"""Probe 981 on exactly specified pre-change actor weights. No fitting."""
import sqlite3
import os,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import roles981 as r
import shift978 as x
import retain979 as h
from shift978 import br,c,l,read,put,sha,hx,ROOT
CAP=160
STUDY=981

def weights(m,s,a):
    if a.count("_")!=2:return x.get(m,s,a)
    *_,sig=h.context(m,s,a)
    cert=c.dest(979,m,s,a)/"checked.json";z=read(cert)
    f=c.folder(979,m,s,a,z["gpu"]);seal=f/"sealed.json";j=read(seal)
    assert z["sealed"]==sha(seal) and z["summary"]==sha(cert.with_name("summary.json"))
    assert j["sig"]==sig and j["job"]==z["gpu"] and j["hashes"]==h.r.assets(f,True)
    return f/"adapter.safetensors",[cert,seal]

def context(m,s,a):
    panel,source=a.split("_",1)
    if source=="Cold":assert s=="94301"
    w,proof=weights(m,s,source)
    assert m in l.MODELS and 94301<=int(s)<=94303
    bundle=r.checked(panel)
    files=[Path(__file__),Path(x.__file__),Path(h.__file__),Path(h.sparse.__file__),Path(h.r.__file__),
          Path(h.state.__file__),Path(x.s72.__file__),*h.v.files(m),r.MANIFEST,*proof]+([w] if w else [])
    sig=dict(model=m,seed=s,arm=a,files={**r.inputs(),**c.pins(files)})
    return bundle,w,sig

def inputs(tk,bundle):
    ids=l.inputs(tk,bundle[1])
    assert max(map(len,ids))+CAP<=4096
    return ids

def assets(folder):
    return c.pins([folder/"environment.json",folder/"generations.json"])

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    bundle,w,sig=context(m,s,a)
    assert not c.dest(STUDY,m,s,a).exists()
    f=c.folder(STUDY,m,s,a,job);f.mkdir(exist_ok=False)
    engine=br.init(m,s,f,w)
    ids=inputs(engine.tok,bundle)
    print(m,a,len(ids),sum(map(len,ids)),max(map(len,ids)),flush=True)
    gens=l.generate(engine,ids,cap=CAP)
    put(f/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,ids=hx(ids),hashes=assets(f),seconds=time.monotonic()-t0,
        peak=torch.cuda.max_memory_allocated()),True)

def analyze(bundle,panel,proposals):
    natural=panel=="Natural"
    items,ps,ix=bundle
    assert len(ps)==len(proposals)
    matrix=[];grades=None
    for t,keys in zip(items,ix,strict=True):
        menus=[]
        for k in (0,1):
            views=[]
            for v in r.VIEWS:
                ids=keys[k][v];obs=[]
                for i,index in enumerate(ids):
                    w=i//2
                    g=r.grade(t,k,w,proposals[index],natural)
                    if grades is None:grades=sorted(g)
                    assert sorted(g)==grades
                    obs.append([g[name] for name in grades])
                views.append(obs)
            menus.append(views)
        matrix.append(menus)
    y=np.asarray(matrix,dtype=np.uint8)
    assert y.shape==(len(items),2,3,1 if natural else 4,len(grades))
    exact=y[...,grades.index("exact")]
    if not natural:
        for name in ("exact","roles","reconciled","fixed_roles"):
            assert not y[:,:,0,:,grades.index(name)].min(axis=-1).any()
    level={"all":exact.min(axis=-1).sum(axis=(0,1)).tolist(),"first":exact[:,:,:,0].sum(axis=(0,1)).tolist(),
           "both":exact.min(axis=-1).min(axis=1).sum(axis=0).tolist()}
    if not natural:
        level["roles"]=y[...,grades.index("roles")].min(axis=-1).sum(axis=(0,1)).tolist()
    return dict(metrics=grades,views=list(r.VIEWS),panel=panel,items=[x["key"] for x in items],matrix=y.tolist(),totals=level)

def verify(job,m,s,a):
    bundle,w,sig=context(m,s,a)
    f=c.folder(STUDY,m,s,a,job);z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    ids=inputs(tk,bundle)
    assert hx(ids)==z["ids"]
    gens=read(f/"generations.json")
    assert len(ids)==len(gens)
    raw=[l.answer(tk,y,cap=CAP) for y in gens]
    parsed=[r.parse(p) for p in raw]
    result=analyze(bundle,a.split("_",1)[0],parsed)
    result.update(model=m,seed=s,arm=a,seconds=z["seconds"],peak=z["peak"],ids=z["ids"],
                  stopped=sum(int(z0["stopped"]) for z0 in raw),queries=len(ids),
                  inputs=sum(map(len,ids)),outputs=sum(map(len,gens)))
    print(m,a,len(result["items"]),result["totals"],flush=True)
    c.certify(f,c.dest(STUDY,m,s,a),result,job)

def pre(m,s="94301"):
    h.h.register(m)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    for panel in ("A","B","Natural"):
        bundle,w,sig=context(m,s,panel+"_B")
        items,ps,ix=bundle
        ids=inputs(tk,bundle)
        for a in ("Auto_Agreement","Auto_Conflict"):
            if (c.dest(974,m,s,a)/"checked.json").exists():assert weights(m,s,a)[0].is_file()
        texts=[None]*len(ids);dup=0
        for x,cells in zip(items,ix,strict=True):
            for k in (0,1):
                for v in r.VIEWS:
                    for i,index in enumerate(cells[k][v]):
                        _,answer=r.world(x,i//2)
                        goal=r.form(x["service"],{t:z[0] for t,z in answer.items()},k)
                        if texts[index] is None:texts[index]=goal
                        elif texts[index]!=goal and v!="F":dup+=1
        seqs=tk(texts,add_special_tokens=False).input_ids
        assert max(map(len,seqs))<CAP
        proposed=[r.parse(l.answer(tk,seq+[tk.eos_token_id],cap=CAP)) for seq in seqs]
        z=analyze(bundle,panel,proposed)
        print(m,panel,len(ids),"max",max(map(len,ids)),max(map(len,seqs)),"duplicated",dup,z["totals"],flush=True)
        if not dup:assert z["totals"]["all"][1:]==[2*len(items)]*2
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
