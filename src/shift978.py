"""Transfer only. Exact 953 two-view simulator task, no fitting or further data."""
import os,sys,time,sqlite3
from pathlib import Path
import migrate953 as x
import state975 as s75
import sparse976 as sparse
import use972 as s72
from migrate953 import c,l,br,ROOT,read,put,hx,sha,CAP
DOC=ROOT/"notes/978_pre.md"
VIEWS="FC"

def get(m,s,a):
    s75.match.h.register(m)
    if a.startswith(("Auto_","Human_")):return s75.weights(m,s,a)
    if a in sparse.ARMS:
        _,_,_,_,_,sig=sparse.context(m,s,a)
        cert=c.dest(976,m,s,a)/"checked.json";z=read(cert)
        f=c.folder(976,m,s,a,z["gpu"]);seal=f/"sealed.json";j=read(seal)
        assert z["sealed"]==sha(seal) and z["summary"]==sha(cert.with_name("summary.json"))
        assert j["sig"]==sig and j["job"]==z["gpu"] and j["hashes"]==sparse.r.assets(f,True)
        return f/"adapter.safetensors",[cert,seal]
    return s72.weights(m,s,a)

def context(m,s,a):
    assert a!="Cold"
    w,proof=get(m,s,a)
    rows={};base=None;files={}
    for v in VIEWS:
        rows[v],q,sig=x.context(m,"95301",v)
        files.update(sig["files"])
        if base is None:base=q
        assert base==q and len(rows[v])==len(q)==916
    files.update(c.pins([w,*proof,Path(__file__),DOC,Path(s75.__file__),Path(s72.__file__),
                          Path(sparse.__file__),Path(s75.match.__file__)]))
    return w,rows,base,dict(model=m,seed=s,arm=a,files=files,panel=hx(base),prompts=hx(rows))

def encode(tk,rows):
    seqs={k:l.inputs(tk,v) for k,v in rows.items()}
    assert max(len(t) for ids in seqs.values() for t in ids)+CAP<=4096
    return seqs
def assets(f):
    return c.pins([f/"environment.json",f/"generations.json"])

def run(m,s,a):
    import torch
    start=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    w,rows,base,sig=context(m,s,a)
    assert not c.dest(978,m,s,a).exists()
    f=c.folder(978,m,s,a,job);f.mkdir(exist_ok=False)
    engine=br.init(m,s,f,w)
    seqs=encode(engine.tok,rows)
    y={}
    for k in VIEWS:
        y[k]=l.generate(engine,seqs[k],cap=CAP)
        print(m,a,k,len(y[k]),round(time.monotonic()-start,2),flush=True)
    put(f/"generations.json",y)
    assert sig==context(m,s,a)[-1]
    put(f/"sealed.json",dict(sig=sig,job=job,ids=hx(seqs),hashes=assets(f),seconds=time.monotonic()-start,
        peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    w,rows,meta,sig=context(m,s,a)
    f=c.folder(978,m,s,a,job);z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    seqs=encode(tk,rows);y=read(f/"generations.json")
    assert hx(seqs)==z["ids"]
    result={}
    for v in VIEWS:
        g,metrics=x.score(tk,meta,y[v])
        result[v]=dict(grades=g,metrics=metrics,inputs=sum(map(len,seqs[v])),outputs=sum(map(len,y[v])))
        print(m,a,v,{k:z0["totals"]["success"] for k,z0 in metrics.items()},flush=True)
    c.certify(f,c.dest(978,m,s,a),dict(model=m,seed=s,arm=a,info=meta,views=result,seconds=z["seconds"],ids=z["ids"]),job)

def pre(m,s="94301",a="B"):
    w,rows,meta,sig=context(m,s,a)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    ids=encode(tk,rows)
    for v in VIEWS:
        cold=c.dest(953,m,"95301",v)/"checked.json"
        if cold.is_file():
            z=read(cold)
            assert z["summary"]==sha(cold.with_name("summary.json"))
            assert read(cold.with_name("summary.json"))["info"]==meta
            seal=c.folder(953,m,"95301",v,z["gpu"])/"sealed.json"
            assert z["sealed"]==sha(seal) and read(seal)["ids"]==hx(ids[v])
    old=s75.match.p.benchmark(s)["books"]["0"]
    books={"source":old,"auto":s75.match.alias(m,s75.match.p.benchmark(s))[0],
           "human":s75.match.p.benchmark(s)["books"]["1"]}
    def identifiers(q):
        fields=set(q.get("properties",{}))
        for z in q.get("properties",{}).values():fields.update(identifiers(z))
        if "items" in q:fields.update(identifiers(q["items"]))
        return fields
    for k,book in books.items():
        overlap={}
        ops={u["action"].split(".")[1] for u in book.values()}
        keys={t for u in book.values() for t in u["fields"].values()}
        for ver in ("old",*x.VERSIONS):
            docs=x.r.docs(ver)
            overlap[ver]=(sorted(ops&set(docs)),sorted(keys&set.union(*(identifiers(z["parameters"]) for z in docs.values()))))
        print(k,"overlap",overlap,flush=True)
    print(m,a,"passed",max(len(t) for group in ids.values() for t in group),flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
