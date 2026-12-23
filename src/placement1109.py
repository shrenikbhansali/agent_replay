"""Rotate four training items cyclically through fixed slots. Each rotation has its own control."""
import os,sys,time,sqlite3
from pathlib import Path
import census1107 as g
from census1107 import c,t,br,q,hx,l,put,sha,read,ap,geo,color,rule,ROOT
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1109_pre.md"
SEED=g.SEED
ITEMS=(116,107,130,153)
TIMES=(4,18,35,60)
EDITS=("width","size","background","height")
def context(m,s,a):
    z,data,w,sig,texts,original=g.context(m,s,"P00")
    for item,j,e in zip(ITEMS,TIMES,EDITS,strict=True):
        x=original[item]
        assert (x["step"],x["slot"],x["edit"])==(j,3,e)
    assert a in ("R0","R1","R2","R3")
    n=int(a[1])
    order=list(ITEMS[n:]+ITEMS[:n])
    units={i:dict(**original[i],placed=TIMES[j]) for j,i in enumerate(order)}
    units[-1]=dict(**original[-1],placed=0)
    sig.update(study=1109,arm=a,block=[-1,*order],rotated=order)
    sig["files"].update(c.pins([HERE,DOC]))
    return z,data,w,sig,texts,units
def rotate(ref,a):
    v=[list(step) for step in ref]
    n=int(a[1])
    for j,b in enumerate(TIMES):
        assert len(v[b-1])==16
        v[b-1][-4:]=ref[TIMES[(j+n)%4]-1][-4:]
    assert sorted(k for step in v for k,_,_,_ in step)==sorted(k for step in ref for k,_,_,_ in step)
    assert (v==ref)==(n==0)
    return v
def identity(rows):
    physical=[[(k,x,y) for k,x,y,w in b] for b in rows]
    return dict(cost=l.summarize(rows),hist=hx([color.old.fingerprint(b,True) for b in rows]),
                targets=hx([[y for _,x,y,w in b if w] for b in rows]),physical=hx(physical))
def prepare(tk,z,texts,data,s,a):
    u,ref,tests,orig=g.prepare(tk,z,texts,data,s)
    baseline=rotate(ref,a);checks=identity(baseline)
    assert checks["cost"]==orig["cost"]
    checks.update(arm=a,base=hx(baseline),literal=orig["literal"],original=orig["base"],inputs=orig["inputs"])
    return (u,orig,ref),baseline,tests,checks
def steps(z,texts,pack,s,ref,checks,case):
    u,orig,base=pack
    old={k:v for k,v in case.items() if k!="placed"}
    org,details=g.steps(z,texts,u,s,base,orig,old)
    rows=rotate(org,checks["arm"])
    for k,v in identity(rows).items():assert checks[k]==v
    assert (case["index"]==-1)==(checks["base"]==hx(rows))
    edits=[(j+1,k) for j,(b,r) in enumerate(zip(rows,ref,strict=True)) for k,(x,y) in enumerate(zip(b,r,strict=True)) if x!=y]
    assert edits==([] if case["index"]==-1 else [(case["placed"],k) for k in range(12,16)])
    assert all(x[:3]==y[:3] for b,r in zip(rows,ref,strict=True) for x,y in zip(b,r,strict=True))
    return rows,dict(case=case,steps=hx(rows),unrotated=details["steps"],selection=details["selected"])
def pre(m):
    tk=q.r.CachedSize(c.get_tokenizer(m));seen={};distinct=set()
    for a in ("R0","R1","R2","R3"):
        z,data,w,sig,texts,units=context(m,SEED,a)
        u,ref,tests,checks=prepare(tk,z,texts,data,SEED,a)
        for i in sig["block"]:
            rows,md=steps(z,texts,u,SEED,ref,checks,units[i])
            assert seen.setdefault(i,md["unrotated"])==md["unrotated"]
            distinct.add(md["steps"])
    assert len(distinct)==20 and len(set(seen.values()))==5
    print("passed",m,checks["cost"],len(distinct),flush=True)
def assets(out):return c.pins([out/"environment.json",out/"generations.json"])
def run(m,s,a):
    import torch
    start=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,w,sig,texts,units=context(m,s,a)
    assert not c.dest(1109,m,s,a).exists()
    out=c.folder(1109,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,w);initial=color.initial(eng)
    u,ref,tests,checks=prepare(q.r.CachedSize(eng.tok),z,texts,data,s,a)
    raw=[];fits=[]
    for j,i in enumerate(sig["block"]):
        if j:ap.core.loadweights(eng,w)
        assert all(p.grad is None for p in eng.params) and initial==color.initial(eng)
        rows,details=steps(z,texts,u,s,ref,checks,units[i])
        t1=time.monotonic();bill=l.train(eng,rows);torch.cuda.synchronize()
        t2=time.monotonic();trained=color.initial(eng)
        assert initial!=trained
        answers=l.generate(eng,tests,cap=geo.CAP)
        assert len(answers)==len(tests)
        raw.append(answers)
        fits.append(dict(**details,bill=bill,trained=trained,train=t2-t1,gen=time.monotonic()-t2,outputs=hx(answers)))
        print(m,a,j,i,trained,hx(answers),round(t2-t1,1),round(time.monotonic()-start,1),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[3]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=assets(out),initial=initial,checks=checks,fits=fits,
         seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    z,data,w,sig,texts,units=context(m,s,a)
    out=c.folder(1109,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    u,ref,tests,checks=prepare(tk,z,texts,data,s,a)
    assert seal["checks"]==checks
    raw=read(out/"generations.json");saved=[];done={};padded=set()
    for i,fit,r in zip(sig["block"],seal["fits"],raw,strict=True):
        rows,details=steps(z,texts,u,s,ref,checks,units[i])
        assert all(fit[k]==v for k,v in details.items())
        assert fit["outputs"]==hx(r) and len(fit["trained"])==64 and fit["trained"]!=seal["initial"]
        l.checkbill(fit["bill"],rows)
        padded.add(fit["bill"]["padded"])
        panels,renders=geo.maps.collect(tk,*data,{"Dual":tests},{"Dual":r})
        for k,v in renders.items():assert done.setdefault(k,v)==v
        saved.append(dict(**details,outputs=fit["outputs"],trained=fit["trained"],panel=panels["Dual"]))
    assert len(padded)==1
    tx=geo.receipt.save(out,{"panels":{str(j):f0["panel"] for j,f0 in enumerate(saved)}},done)
    body=dict(model=m,seed=s,arm=a,checks=checks,initial=seal["initial"],seconds=seal["seconds"],
              padded=next(iter(padded)),fits=saved,executed=tx,calls=len(done))
    c.certify(out,c.dest(1109,m,s,a),body,job,dict(executed=tx))
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

