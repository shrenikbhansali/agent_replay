"""Collect four actually tried versions per practice request from stock models."""
import os,sqlite3,sys,time,tempfile
from pathlib import Path
import repeat1080 as prior
from repeat1080 import stem,w,q,c,l,d,ROOT,br,read,hx,put,sha,CAP
DOC=ROOT/"notes/1092_pre.md"
HERE=Path(__file__).resolve()
SEED="107801"
ARM="Grid"
def context(m,s,a):
    assert s==SEED and a==ARM
    f,folder,dest,trail,pins=prior.history(m)
    return f,folder,dest,dict(model=m,seed=s,arm=a,files={**pins,**c.pins([HERE,DOC,stem.DOC,stem.HERE,prior.HERE,prior.DOC])})
def grid(f):
    seq=[(x,0,t,c0,r,0) for x in f["groups"]["practice"] for t in (0,1) for c0,r in d.PROFILES]
    assert len(seq)==4096
    assert all(d.intended(*t) in f["records"] and d.stale(*t) in f["records"] and d.logged(*t) in f["records"] for t in seq)
    return seq
def encode(tk,f):
    seq={"grid":grid(f)}
    ids,design=w.encode_direct(tk,seq)
    heads=stem.headers(tk)
    prefix,actual=stem.plan(tk,seq["grid"],ids["grid"],heads)
    info={"grid":dict(prefixed=hx(actual),stem=hx(prefix),n=sum(map(len,prefix)))}
    return seq,ids,design,heads,info
def assets(f):return stem.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    f,folder,dest,sig=context(m,s,a)
    assert not c.dest(1092,m,s,a).exists()
    out=c.folder(1092,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,None)
    seq,ids,design,heads,info=encode(q.r.CachedSize(eng.tok),f)
    t1=time.monotonic()
    raw={"grid":stem.generate(eng,seq["grid"],ids["grid"],heads)}
    timing=time.monotonic()-t1
    print(m,len(raw["grid"]),sum(map(len,raw["grid"])),timing,flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),design=design,heads=heads,info=info,timing=timing,
           seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    f,folder,dest,sig=context(m,s,a)
    out=c.folder(1092,m,s,a,job);z=read(out/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    pack=encode(tk,f)
    assert pack[2:]==(z["design"],z["heads"],z["info"])
    raw=read(out/"generations.json")
    panels,records=stem.evaluate(tk,f,pack,raw)
    panel=panels["grid"]["Direct"]
    app=panel["grades"]["approved"]
    strings=[c.decoded(tk,y[:-1]) if ok else None for ok,y in zip(app,raw["grid"],strict=True)]
    assert all((text is not None)==bool(ok) and (not ok or l.stopped(tk,y)) for text,y,ok in zip(strings,raw["grid"],app,strict=True))
    for t,ok,key in zip(pack[0]["grid"],app,panel["transactions"],strict=True):
        assert bool(ok)==(key==d.intended(*t))
    index=[4*j+2*x[3]+x[4] for j,x in enumerate(d.sequence(f["groups"],"practice"))]
    old=read(dest/"summary.json")["panels"]["practice"]["Direct"]
    history=read(folder/"generations.json")["practice"]
    match=dict(n=len(index),index=hx(index),same=sum(y==raw["grid"][i] for i,y in zip(index,history,strict=True)),
        grade=sum(u==app[i] for i,u in zip(index,old["grades"]["approved"],strict=True)))
    assert match["n"]==1024
    print(m,match,sum(app),flush=True)
    body={k:z[k] for k in ("design","heads","info","timing","seconds","peak")}
    w.register(out,1092,job,m,s,a,dict(**body,panels=panels,match=match,text=strings),records)
def pre(m):
    f,folder,dest,sig=context(m,SEED,ARM)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    pack=encode(tk,f)
    rows=pack[0]["grid"];heads=pack[3]
    op=[t[0]["op"] for t in rows]
    texts=[d.truth(*t)[len(k+' {"'):] for k,t in zip(op,rows)]
    tok=tk(texts,add_special_tokens=False).input_ids
    raw={"grid":[heads[k]+v+[tk.eos_token_id] for k,v in zip(op,tok,strict=True)]}
    assert max(map(len,raw["grid"]))<CAP
    panels,records=stem.evaluate(tk,f,pack,raw)
    assert all(panels["grid"]["Direct"]["grades"]["approved"])
    assert [d.prompt(*rows[4*j+2*t[3]+t[4]]) for j,t in enumerate(d.sequence(f["groups"],"practice"))]==[d.prompt(*t) for t in d.sequence(f["groups"],"practice")]
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),records)
    print("passed",m,len(rows),len(records),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
