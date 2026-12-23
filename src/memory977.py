"""Apply frozen policies of 971 to committed dialogue memory. Grade only in a subsequent CPU job."""
import sqlite3
import os,sys,time
from pathlib import Path
import chat977 as chat
import query971 as q
from query971 import l,br,c,read,put,ROOT,hx,sha,CAP

def adapter(m,s,a):
    data,ref=q.context(m,s,a)
    source=c.dest(971,m,s,a)/"checked.json";z=read(source)
    d=c.folder(971,m,s,a,z["gpu"])
    seal=d/"sealed.json";y=read(seal)
    assert z["sealed"]==sha(seal) and z["summary"]==sha(source.with_name("summary.json"))
    assert y["sig"]==ref and y["hashes"]==q.assets(d,a) and y["job"]==z["gpu"]
    w=None if a=="Cold" else d/"adapter.safetensors"
    return data,w,{**ref["files"],**c.pins([source,seal]+([w] if w else []))}

def context(m,s,a):
    data,w,linked=adapter(m,s,a);bundle=chat.checked(data)
    src=c.pins([Path(__file__),chat.MANIFEST,ROOT/"src"/"check977.py",ROOT/"src"/"draftexec.py"])
    sig=dict(model=m,seed=s,arm=a,files={**linked,**chat.pins(),**src})
    return data,bundle,w,sig

def encode(tk,bundle):
    inputs=l.inputs(tk,bundle[2])
    assert len(inputs)==2718 and max(map(len,inputs))+CAP<=4096
    return inputs

def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    data,bundle,w,sig=context(m,s,a)
    assert not c.dest(977,m,s,a).exists()
    folder=c.folder(977,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    inputs=encode(engine.tok,bundle)
    y=l.generate(engine,inputs,cap=CAP)
    put(folder/"generations.json",y)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,ids=hx(inputs),hashes=q.assets(folder,"Cold"),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    import check977
    data,bundle,w,sig=context(m,s,a)
    folder=c.folder(977,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==q.assets(folder,"Cold")
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    inputs=encode(tk,bundle)
    assert z["ids"]==hx(inputs)
    y=read(folder/"generations.json")
    assert len(y)==len(inputs)
    parsed=[q.statement(tk,toks) for toks in y]
    turns,records,_,layout=bundle
    commands={x["uid"]:{v:parsed[k] for v,k in views.items()} for x,views in zip(turns,layout,strict=True)}
    scores=check977.evaluate(data,bundle,commands)
    for k in ["exact","silent","invalid"]:
        print(k,{v:sum(x["grades"][v][k] for x in scores) for v in scores[0]["grades"]},flush=True)
    c.certify(folder,c.dest(977,m,s,a),dict(model=m,seed=s,arm=a,rows=scores,
              inputs=sum(map(len,inputs)),outputs=sum(map(len,y)),ids=z["ids"],seconds=z["seconds"],
              score_source=check977.GRADED,peak=z["peak"]),job)
def pre(m,s="97101"):
    q.register(m)
    bundle=chat.checked(q.d.checked())
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    inputs=encode(tk,bundle)
    print(m,len(inputs),max(map(len,inputs)),sum(map(len,inputs)),flush=True)
    if (c.dest(971,m,s,"Stable")/"checked.json").is_file():
        assert context(m,s,"Stable")[2].is_file() and context(m,s,"Cold")[2] is None
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
