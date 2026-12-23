"""One attempt with a fixed assistant stem. Pay only for the suffix that the agent generated."""
import os,time,sqlite3,sys,tempfile
from pathlib import Path
import header1078 as stem
import credit1073 as old
from credit1073 import w,c,q,l,d,put,sha,read,hx,ROOT,ap,br,CAP
DOC=ROOT/"notes/1080_pre.md"
HERE=Path(__file__).resolve()
ARMS=old.ARMS
def history(m):
    fixture,stamp=stem.context(m,"107801","Stem")
    dest=c.dest(1078,m,"107801","Stem")
    proof=read(dest/"checked.json")
    folder=c.folder(1078,m,"107801","Stem",proof["gpu"])
    trail=folder/("executed_"+proof["cpu"]+".json")
    seal=read(folder/"sealed.json")
    assert seal["sig"]==stamp and seal["job"]==proof["gpu"]
    assert proof["sealed"]==sha(folder/"sealed.json") and proof["summary"]==sha(dest/"summary.json")
    assert proof["executed"]==c.pins([trail]) and seal["hashes"]==stem.assets(folder)
    pins={**stamp["files"],**seal["hashes"],**proof["executed"],**c.pins([folder/"sealed.json",dest/"checked.json",dest/"summary.json"])}
    return fixture,folder,dest,trail,pins
def context(m,s,a):
    assert 107301<=int(s)<=107309 and a in ARMS
    fixture,folder,dest,trail,pins=history(m)
    return fixture,folder,dest,trail,dict(model=m,seed=s,arm=a,files={**pins,**c.pins([HERE,DOC,old.HERE,old.DOC])})
def evidence(tk,s,fixture,folder,dest,trail,gate="approved"):
    log,seq,ids,design=old.collect(tk,fixture,folder,dest,trail,gate=gate)
    z=read(folder/"sealed.json")
    heads=stem.headers(tk);assert heads==z["heads"] and design==z["design"]
    for n,items in seq.items():
        prefix,actual=stem.plan(tk,items,ids[n],heads)
        assert z["info"][n]==dict(prefixed=hx(actual),stem=hx(prefix),n=sum(map(len,prefix)))
    assert all(not y or y[:len(heads[op])]==heads[op] for op,t,k,y in log)
    base=old.bank(tk,log,s)
    assert len(base[0])>=1
    exposed={hx([digest,text]):(ids["practice"][j]+heads[op],y[len(heads[op]):]) for j,(op,text,digest,y) in enumerate(log) if y}
    mapping={hx([digest,text]):heads[op] for op,text,digest,y in log}
    tests=("test","word")
    pack=({n:seq[n] for n in tests},{n:ids[n] for n in tests},{n:design[n] for n in tests},heads,{n:z["info"][n] for n in tests})
    return base,mapping,exposed,pack
def edit(rows,mapping):
    out=[]
    for step in rows:
        batch=[]
        for key,x,y,z in step:
            start=mapping[key];n=len(start)
            assert y[:n]==start and n<len(y)<=CAP
            full=x+start;suffix=y[n:]
            assert full+suffix==x+y and len(full+suffix)<=4096
            batch.append((key,full,suffix,z))
        out.append(batch)
    return out
def allocate(material,s,a):
    data,mapping,exposed,pack=material
    raw,meta=old.assign(data,a,s)
    rows=edit(raw,mapping)
    assert all(exposed[key][1]==suffix for batch in rows for key,inp,suffix,wt in batch)
    if a=="Replay":assert {k:(pi,y) for step in rows for k,pi,y,t in step if t}==exposed
    assert len(exposed)==meta["entries"]
    meta=dict(meta,old_active=meta["active"],old_physical=meta["physical"],old_expanded=meta["expanded"],
          targets=hx([[(key,y) for key,x,y,z in batch] for batch in rows]),
          physical=hx([old.fingerprint(batch,False) for batch in rows]),
          active=hx([old.fingerprint(batch,True) for batch in rows]),
          expanded=hx([[(key,x,y) for key,x,y,z in batch] for batch in rows]),
          source=hx(exposed),evaluation=pack[2])
    return rows,meta
def prep(tk,m,s,a,fixture,folder,dest,trail):
    material=evidence(tk,s,fixture,folder,dest,trail)
    rows,meta=allocate(material,s,a)
    if a in ("Half","Any","All","Pair","Unrelated"):
        _,other=allocate(material,s,"Split" if a=="Unrelated" else "Replay")
        for key in ("targets","physical","active","source"):assert meta[key]==other[key]
    return rows,material[3],meta
def assets(f):return old.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    fixture,folder,dest,trail,sig=context(m,s,a)
    assert not c.dest(1080,m,s,a).exists()
    f=c.folder(1080,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,None)
    rows,pack,meta=prep(q.r.CachedSize(eng.tok),m,s,a,fixture,folder,dest,trail)
    print(m,s,a,l.summarize(rows),meta["eligible"],meta["changed"],flush=True)
    bill=l.train(eng,rows)
    ap.core.save(eng,f/"adapter.safetensors");t1=time.monotonic()
    seq,ids,design,heads,info=pack
    out={}
    for name,items in seq.items():
        out[name]=stem.generate(eng,items,ids[name],heads)
        print(m,a,name,len(items),round(time.monotonic()-t0,2),flush=True)
    put(f/"generations.json",out)
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),details=meta,bill=bill,hashes=assets(f),
        seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    fixture,folder,dest,trail,sig=context(m,s,a)
    f=c.folder(1080,m,s,a,job);z=read(f/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==assets(f)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,pack,meta=prep(tk,m,s,a,fixture,folder,dest,trail)
    assert z["steps"]==hx(rows) and z["details"]==meta
    l.checkbill(z["bill"],rows)
    panels,records=stem.evaluate(tk,fixture,pack,read(f/"generations.json"))
    body=dict(details=meta,panels=panels,train=z["train"],seconds=z["seconds"],peak=z["peak"],
        cost=l.summarize(rows),padded=z["bill"]["padded"])
    w.register(f,1080,job,m,s,a,body,records)
def pre(m,s="107301"):
    fixture,folder,dest,trail,sig=context(m,s,"Replay")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    material=evidence(tk,s,fixture,folder,dest,trail)
    same={}
    for a in ARMS:
        rows,t=allocate(material,s,a)
        for key in ("source","targets","entries"):assert same.setdefault(key,t[key])==t[key]
        if a!="NoDocs":assert same.setdefault("physical",t["physical"])==t["physical"]
        if a not in ("NoDocs","Unrelated"):assert same.setdefault("expanded",t["expanded"])==t["expanded"]
        if a in ("Replay","All","Any","Half","Pair"):assert same.setdefault("replay",t["active"])==t["active"]
        if a in ("Split","Unrelated"):assert same.setdefault("split",t["active"])==t["active"]
        print(m,a,l.summarize(rows)["nonzero"],t["eligible"],t["changed"],flush=True)
    rows,pack,meta=prep(tk,m,s,"Half",fixture,folder,dest,trail)
    raw=read(folder/"generations.json")
    panels,records=stem.evaluate(tk,fixture,pack,{n:raw[n] for n in pack[0]})
    before=read(dest/"summary.json")
    assert all(panels[k]==before["panels"][k] for k in panels)
    with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),records)
    print("passed",m,s,meta["stats"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
