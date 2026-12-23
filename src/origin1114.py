"""Replay the identical verified map histories from a stock or a previously competent learner."""
import os,sys,time,sqlite3
from pathlib import Path
import single1106 as t
from single1106 import ROOT,c,geo,read,put,sha,l,hx,ap,q,br,color,f
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1114_pre.md"
POLICIES=("Min","One","Coin")
STARTS=("Cold","Mixed")
def label(a):
    orig,p=a.split("_")
    assert orig in STARTS and p in POLICIES
    return orig,"G_"+p
def context(m,s,a):
    orig,pa=label(a)
    z,data,_,sig,texts=t.setup(m,s,pa)
    assert sig["study"]==1095 and s=="106601"
    if orig=="Cold":
        _,_,files=geo.maps.context(m,s,orig)
        weights=None;pins=files["files"]
    else:
        task,ref,raw,path,pins=geo.history(m,s,orig)
        assert (task,ref)==data
        weights=raw/"adapter.safetensors"
    sig.update(arm=a,initial=sha(weights) if weights else None,origin=orig)
    sig["files"].update(pins);sig["files"].update(c.pins([HERE,DOC]))
    return z,data,weights,sig,texts
def prep(tk,m,s,a,z,data,texts):
    orig,pa=label(a)
    rows,tests,meta=t.prep(tk,z,s,pa,data,texts)
    # References are the original independent executions. No baseline evaluation is needed to construct the weights.
    st,k=(1106,"G_One") if pa=="G_One" else (1095,"G_"+("olmo7" if pa=="G_Min" else "ms24"))
    dest=c.dest(st,m,s,k);proof=read(dest/"checked.json")
    assert sha(dest/"summary.json")==proof["summary"]
    ref=read(dest/"summary.json")
    assert (ref["model"],ref["seed"],ref["arm"])==(m,s,k)
    assert ref["steps"]==hx(rows) and ref["cost"]==l.summarize(rows)
    for name in ("physical","answers","targets","hist","full_order","n","tests","unique"):
        assert meta[name]==ref["details"][name]
    return rows,tests,dict(**meta,reference=c.pins([dest/"checked.json",dest/"summary.json"]))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    z,data,w,sig,texts=context(m,s,a)
    assert not c.dest(1114,m,s,a).exists()
    out=c.folder(1114,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,w);initial=color.initial(eng)
    rows,tests,meta=prep(q.r.CachedSize(eng.tok),m,s,a,z,data,texts)
    print(m,s,a,initial,meta["crossings"],l.summarize(rows),flush=True)
    t1=time.monotonic();bill=l.train(eng,rows);ap.core.save(eng,out/"adapter.safetensors")
    t2=time.monotonic();raw={}
    for k,vec in tests.items():
        raw[k]=l.generate(eng,vec,cap=geo.CAP)
        print(k,len(vec),round(time.monotonic()-tic,2),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[3]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=f.assets(out),steps=hx(rows),initial=initial,
          details=meta,bill=bill,seconds=time.monotonic()-tic,train=t2-t1,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    z,data,w,sig,texts=context(m,s,a)
    out=c.folder(1114,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==f.assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,meta=prep(tk,m,s,a,z,data,texts)
    assert seal["details"]==meta and seal["steps"]==hx(rows)
    l.checkbill(seal["bill"],rows)
    body=dict(cost=l.summarize(rows),padded=seal["bill"]["padded"],
       **{k:seal[k] for k in ("details","steps","initial","seconds","train","peak")})
    raw=read(out/"generations.json")
    panels,images=geo.maps.collect(tk,*data,tests,raw)
    geo.receipt.register(out,1114,job,m,s,a,dict(**body,panels=panels),images)
def pre(m,origins="Cold"):
    tk=q.r.CachedSize(c.get_tokenizer(m));s="106601"
    fixed={};init={};same={}
    for o in origins.split(","):
        for pol in POLICIES:
            a=o+"_"+pol
            z,data,w,sig,texts=context(m,s,a)
            rows,tests,meta=prep(tk,m,s,a,z,data,texts)
            for name in ("physical","answers","targets","hist","full_order","n","tests","unique","literal"):
                assert fixed.setdefault(name,meta[name])==meta[name]
            assert same.setdefault(pol,hx(rows))==hx(rows)
            assert fixed.setdefault("cost",l.summarize(rows))==l.summarize(rows)
            assert init.setdefault(o,sig["initial"])==sig["initial"]
            assert (o=="Cold")==bool(w is None)
            print(m,a,l.summarize(rows),meta["crossings"],hx(rows),flush=True)
    assert len(set(init.values()))==len(init) and len(set(same.values()))==3
    print("passed",m,origins,flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
