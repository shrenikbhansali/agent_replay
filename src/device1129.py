"""Exact numerical reproducibility on a second accelerator. No new intervention."""
import os,sys,time,sqlite3
from pathlib import Path
import adam1119 as f
from adam1119 import c,g,st,br,ap,l,q,color,ROOT,hx,sha,put,read,SEED,geo
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1129_pre.md"
def context(m,s,a):
    assert a=="H100" and m in ("gr8","o37")
    z,data,w,sig,texts,units,source=f.context(m,s,"Adam")
    pins=dict(sig["files"]);pins.update(c.pins([HERE,DOC,Path(st.__file__)]))
    baseline=st.check(1107,m,s,"P00",pins)
    path=c.folder(1107,m,s,"P00",source["job"])
    pins.update(source["hashes"])
    assert "H200" in read(path/"environment.json")["device"]
    return z,data,w,dict(model=m,seed=s,arm=a,files=pins,control=source["job"]),texts,units,source
def check(fits,raw,rows,out,source):
    path=c.folder(1107,source["sig"]["model"],SEED,"P00",source["job"])
    old=read(path/"generations.json")
    assert len(fits)==len(raw)==2 and "H100" in read(out/"environment.json")["device"]
    result=[]
    for j,w in enumerate("AO"):
        ref=source["fits"][j];fit=fits[j]
        l.checkbill(fit["bill"],rows[w])
        assert fit["steps"]==hx(rows[w])==ref["steps"] and fit["initial"]==source["initial"]
        assert len(raw[j])==1600 and fit["outputs"]==hx(raw[j])
        result.append(dict(**{k:fit[k]==ref[k] for k in ("bill","steps","trained","outputs")},
                   identical=raw[j]==old[j],loss=fit["bill"]["loss"]==ref["bill"]["loss"],
                   grad=fit["bill"]["grad"]==ref["bill"]["grad"],padded=fit["bill"]["padded"]==ref["bill"]["padded"]))
    return result
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    z,data,w,sig,texts,units,source=context(m,s,a)
    assert not c.dest(1129,m,s,a).exists()
    out=c.folder(1129,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,w)
    rows,tests,_,meta=f.prepare(q.r.CachedSize(r.tok),z,data,texts,units,source)
    raw=[];fits=[]
    for i,k in enumerate("AO"):
        if i:ap.core.loadweights(r,w)
        initial=color.initial(r)
        assert initial==source["initial"] and all(p.grad is None for p in r.params)
        bill=l.train(r,rows[k]);end=color.initial(r)
        raw.append(l.generate(r,tests,cap=geo.CAP))
        fits.append(dict(bill=bill,initial=initial,trained=end,steps=hx(rows[k]),outputs=hx(raw[-1])))
    put(out/"generations.json",raw)
    result=check(fits,raw,rows,out,source)
    print(result,flush=True)
    assert sig==context(m,s,a)[3]
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=g.assets(out),meta=meta,comparisons=result,
        fits=fits,seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    z,data,w,sig,texts,units,source=context(m,s,a)
    out=c.folder(1129,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["job"]==job and seal["sig"]==sig and seal["hashes"]==g.assets(out)
    rows,tests,_,meta=f.prepare(q.r.CachedSize(c.get_tokenizer(m)),z,data,texts,units,source)
    result=check(seal["fits"],read(out/"generations.json"),rows,out,source)
    assert meta==seal["meta"] and result==seal["comparisons"]
    c.certify(out,c.dest(1129,m,s,a),dict(model=m,seed=s,arm=a,identical=all(all(v.values()) for v in result),
              comparisons=result,seconds=seal["seconds"]),job)
def pre(m):
    z,data,w,sig,texts,units,source=context(m,SEED,"H100")
    rows,tests,_,meta=f.prepare(q.r.CachedSize(c.get_tokenizer(m)),z,data,texts,units,source)
    assert all(hx(rows[k])==source["fits"][i]["steps"] for i,k in enumerate("AO"))
    print("passed",m,len(tests),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
