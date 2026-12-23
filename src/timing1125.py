"""Move a weights-only restart by one or several steps around a single approved context pair."""
from pathlib import Path
import os,sys,time,sqlite3,copy
import adam1119 as cut
import placement1109 as place
from adam1119 import c,st,br,t,q,hx,sha,put,read,l,color,geo,ROOT,SEED
HERE=Path(__file__).resolve()
DOC={s:ROOT/("notes/%s_pre.md"%s) for s in (1125,1126)}
TIMES={"Near":(17,19),"Far":(21,28),**{"R"+str(i):(17,18) for i in (1,2,3)}}
def parse(a):
    assert a in TIMES
    return (1125,1107,"P00",[0,1]) if a in ("Near","Far") else (1126,1109,a,[0,2])

def context(m,s,a):
    study,parent,arm,select=parse(a)
    pins=c.pins([HERE,DOC[study],cut.HERE,cut.DOC,place.HERE,place.DOC,t.HERE,t.DOC,
                 t.b.HERE,t.b.DOC,Path(st.__file__)])
    body=st.check(parent,m,s,arm,pins)
    pr=read(c.dest(parent,m,s,arm)/"checked.json")
    out=c.folder(parent,m,s,arm,pr["gpu"]);seal=read(out/"sealed.json")
    if parent==1107:
        source=cut.g.context(m,s,"P00")
        assets=cut.g.assets(out)
    else:
        source=place.context(m,s,a)
        assets=place.assets(out)
    assert seal["hashes"]==assets and seal["sig"]==source[3]
    assert seal["job"]==pr["gpu"] and pr["sealed"]==sha(out/"sealed.json")
    assert body["checks"]==seal["checks"] and body["initial"]==seal["initial"]
    pins.update(assets);pins.update(c.pins([out/"sealed.json"]));pins.update(source[3]["files"])
    fits={w:seal["fits"][i] for w,i in zip("AO",select,strict=True)}
    for w,i in zip("AO",select,strict=True):
        assert fits[w]["steps"]==body["fits"][i]["steps"]
        assert fits[w]["outputs"]==body["fits"][i]["panel"]["outputs"]
    assert fits["A"]["case"]["index"]==-1
    case=fits["O"]["case"]
    assert case["placed" if parent==1109 else "step"]==18
    sig=dict(study=study,parent=parent,model=m,seed=s,arm=a,files=pins,change=case["index"],
             times=list(TIMES[a]),ref=pr["gpu"])
    return source,sig,seal,fits
def prepare(tk,source,sig,seal,fits):
    z,data,w,prior,texts,units=source
    if sig["parent"]==1107:
        rows,tests,_,_=cut.prepare(tk,z,data,texts,units,seal)
    else:
        bundle,ref,tests,checks=place.prepare(tk,z,texts,data,SEED,sig["arm"])
        assert checks==seal["checks"]
        rows={}
        for word,fit in fits.items():
            index=fit["case"]["index"]
            assert units[index]==fit["case"]
            rows[word],md=place.steps(z,texts,bundle,SEED,ref,checks,units[index])
            assert all(fit[k]==v for k,v in md.items())
    for w,v in rows.items():
        assert hx(v)==fits[w]["steps"] and len(v)==63
        l.checkbill(fits[w]["bill"],v)
    assert [j+1 for j,(x,y) in enumerate(zip(rows["A"],rows["O"],strict=True)) if x!=y]==[18]
    assert len(tests)==1600
    meta=dict(steps={w:hx(v) for w,v in rows.items()},prefix=hx(rows["A"][:17]),
              suffix=hx(rows["A"][18:]),eval=hx(tests))
    return rows,tests,meta
def validate(train,raw,rows,sig,fits):
    assert set(train)==set(raw)=={w+str(n) for w in "AO" for n in sig["times"]}
    fixed={}
    for k,trace in train.items():
        v=rows[k[0]];step=int(k[1:])
        l.checkbill(trace["bill"],v)
        control=fits[k[0]]["bill"]
        assert trace["before"]["moments"]["n"]==step
        assert trace["before"]["weights"]==trace["restart"] and trace["buffers"]==0
        assert trace["end"]["moments"]["n"]==63-step
        assert trace["bill"]["padded"]==control["padded"]
        for field in ("loss","grad"):
            assert trace["bill"][field][:step+1]==control[field][:step+1]
        if step==17:assert fixed.setdefault(17,trace["before"])==trace["before"]
        assert len(raw[k])==1600 and hx(raw[k])==trace["output"]
    return True
def execute(r,rows,tests,sig,fits):
    import torch
    def new():
        return torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
    tic=time.monotonic();r.net.train();r.opt=None
    opt=new()
    first=[t.step(r,opt,rows["A"][j],j) for j in range(17)]
    opt.zero_grad(set_to_none=True)
    prior=t.snapshot(r,opt);prefix=cut.identity(r,opt)
    train={};raw={}
    for w in "AO":
        t.restore(r,opt,(prior[0],copy.deepcopy(prior[1])))
        assert cut.identity(r,opt)==prefix
        steps=rows[w];stats=list(first)
        for n in sig["times"]:
            key=w+str(n)
            for j in range(len(stats),n):stats.append(t.step(r,opt,steps[j],j))
            opt.zero_grad(set_to_none=True);snapshot=t.snapshot(r,opt)
            before=cut.identity(r,opt)
            reset=new();after=color.initial(r);zero=len(reset.state)
            assert before["weights"]==after and not zero and all(v.grad is None for v in r.params)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                events=list(stats)
                for j in range(n,63):events.append(t.step(r,reset,steps[j],j))
                reset.zero_grad(set_to_none=True)
                end=cut.identity(r,reset)
                raw[key]=cut.generate(r,tests)
                train[key]=dict(bill=cut.bill(steps,events),before=before,restart=after,
                         buffers=zero,end=end,output=hx(raw[key]))
                print(key,train[key]["output"],round(time.monotonic()-tic,2),flush=True)
            del reset
            t.restore(r,opt,snapshot)
            assert cut.identity(r,opt)==before
            del snapshot
    assert validate(train,raw,rows,sig,fits)
    return train,raw,prefix
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    source,sig,seal,fits=context(m,s,a)
    study=sig["study"]
    assert not c.dest(study,m,s,a).exists()
    out=c.folder(study,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,source[2])
    assert color.initial(r)==seal["initial"]
    rows,tests,meta=prepare(q.r.CachedSize(r.tok),source,sig,seal,fits)
    train,raw,prefix=execute(r,rows,tests,sig,fits)
    put(out/"training.json",train);put(out/"generations.json",raw)
    assert context(m,s,a)[1]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,initial=seal["initial"],hashes=cut.assets(out),
         meta=meta,prefix=prefix,seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    source,sig,seal,fits=context(m,s,a)
    study=sig["study"]
    out=c.folder(study,m,s,a,job);record=read(out/"sealed.json")
    assert record["sig"]==sig and record["hashes"]==cut.assets(out) and record["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,tests,meta=prepare(tk,source,sig,seal,fits)
    assert record["initial"]==seal["initial"] and record["meta"]==meta
    raw=read(out/"generations.json");train=read(out/"training.json")
    assert validate(train,raw,rows,sig,fits)
    done={};panels={}
    for k,generated in raw.items():
        if k.endswith("17"):assert train[k]["before"]==record["prefix"]
        tab,tx=geo.maps.collect(tk,*source[1],{"Dual":tests},{"Dual":generated})
        panels[k]=tab["Dual"]
        for m0,v in tx.items():assert done.setdefault(m0,v)==v
    geo.receipt.register(out,study,job,m,s,a,dict(panels=panels,meta=meta,initial=seal["initial"],
        prefix=record["prefix"],seconds=record["seconds"]),done)
def pre(m,a):
    source,sig,seal,fits=context(m,SEED,a)
    rows,tests,meta=prepare(q.r.CachedSize(c.get_tokenizer(m)),source,sig,seal,fits)
    print("passed",m,a,sig["change"],sig["times"],len(tests),flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
