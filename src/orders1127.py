"""Reshuffle 249 approved requests together. Fixed and fresh independent choices among prompts."""
import os,time,sys,sqlite3
from pathlib import Path
import census1107 as g
import placement1109 as place
import cxstats as st
from census1107 import c,t,q,rule,br,l,ap,geo,sha,hx,put,read,ROOT,SEED,color
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1127_pre.md"
NAMES=("Agree","One","Coin","Fresh")
ORDERS=("K1","K2","K3","K4")
LOCK=c.P/"1127"/"locked.json"

def assign(z,texts,a):
    assert a in ORDERS
    salt=int(a[1]);ids=z["design"]["keys"];plan=z["groups"][z["task"]]
    order=sorted(plan["kept"],key=lambda i:hx(["1127 order",salt,ids[i]]))
    pref=[int(hx(["1127 pairing",salt,ids[i]]),16)%2 for i in plan["kept"]]
    vec=t.assignment(z,t.SOURCE,pref)
    fresh={**plan,"preferred":pref,"assignment":{**plan["assignment"],t.SOURCE:vec}}
    new={**z,"groups":{**z["groups"],z["task"]:fresh}}
    all_={};choices={};shared={}
    for name in NAMES:
        trial=new if name=="Fresh" else t.alternate(z,texts,"Min" if name=="Agree" else name)[0]
        v=trial["groups"][z["task"]]["assignment"][t.SOURCE]
        literal,prompts=t.check_text(z,texts[t.SOURCE],v)
        assert shared.setdefault("literal",literal)==literal
        paired=dict(zip(plan["kept"],v,strict=True))
        for i in order:
            for j in (paired[i],3-paired[i]):
                assert z["masks"][t.SOURCE][i][j]
                assert texts[t.SOURCE][4*i+j]==z["design"]["targets"][4*i+j]
        choices[name]=dict(n=sum(v),credit=hx(v),prompts=prompts)
        all_[name]=trial
    assert len(set(x["credit"] for x in choices.values()))==4
    assert len(order)==249 and len(set(order))==249 and order!=rule.selected(z,SEED)
    return all_,dict(order=order,step=1+order.index(107)//4,slot=order.index(107)%4,
                     literal=shared["literal"],choices=choices)
def lock():
    z,data,w,sig,texts,units=g.context("gr8",SEED,"P00")
    pins=c.pins([HERE,DOC,g.HERE,g.DOC,place.HERE,Path(st.__file__)]);pins.update(sig["files"])
    plan={a:assign(z,texts,a)[1] for a in ORDERS}
    assert len({hx(x["order"]) for x in plan.values()})==4
    for name in NAMES:
        assert len({p["choices"][name]["credit"] for p in plan.values()})==(4 if name=="Fresh" else 1)
    print([(a,p["step"],p["choices"]["Fresh"]["n"]) for a,p in plan.items()],flush=True)
    st.export(LOCK,dict(pins=pins,plan=plan,job=os.environ["SLURM_JOB_ID"]))
def context(m,s,a):
    assert a in ORDERS and s==SEED
    z,data,w,sig,texts,units=g.context(m,s,"P00")
    lock=read(LOCK)
    assert all(sha(ROOT/k)==v for k,v in lock["pins"].items())
    sig.update(study=1127,arm=a,plan=lock["plan"][a],block=list(NAMES))
    sig["files"].update(c.pins([HERE,DOC,LOCK,place.HERE,Path(st.__file__)]))
    return z,data,w,sig,texts
def prepare(tk,z,data,w,sig,texts):
    programs,plan=assign(z,texts,sig["arm"])
    assert plan==sig["plan"]
    units,ref,tests,base=g.prepare(tk,z,texts,data,SEED)
    original=rule.selected(z,SEED)
    histories={};fixed={};records={}
    for name,trial in programs.items():
        rows,info=rule.prepare(units,trial,SEED,t.SOURCE)
        assert info["failed"]==0 and info["paired"] and info["conversion"]==plan["choices"][name]["n"]
        assert info["answers"]==base["answers"] and info["hist"]==base["hist"]
        flat=[row for batch in rows for row in batch]
        requests={i:flat[4*j:4*j+4] for j,i in enumerate(original)}
        batches=[]
        for j,i in enumerate(plan["order"]):
            if not j%4:batches.append([])
            batches[-1].extend(requests[i])
        assert len(batches)==63 and len(batches[-1])==4
        identity=place.identity(batches)
        assert identity["cost"]==base["cost"]
        assert fixed.setdefault("identity",identity)==identity
        histories[name]=batches
        records[name]=dict(steps=hx(batches),original=hx(rows),**plan["choices"][name])
    assert len(set(r["steps"] for r in records.values()))==4
    delta=[(j+1,i) for j,(old,new) in enumerate(zip(histories["Agree"],histories["One"],strict=True))
                       for i,(x,y) in enumerate(zip(old,new,strict=True)) if x!=y]
    assert delta==[(plan["step"],4*plan["slot"]+i) for i in range(4)]
    return histories,tests,dict(**fixed,records=records,inputs=hx(tests),literal=plan["literal"])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    v=context(m,s,a);w=v[2];sig=v[3]
    assert not c.dest(1127,m,s,a).exists()
    out=c.folder(1127,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,w);initial=color.initial(r)
    histories,tests,meta=prepare(q.r.CachedSize(r.tok),*v)
    raw={};fits={}
    for j,k in enumerate(NAMES):
        if j:ap.core.loadweights(r,w)
        assert color.initial(r)==initial and all(p.grad is None for p in r.params)
        bill=l.train(r,histories[k]);trained=color.initial(r)
        assert initial!=trained
        raw[k]=l.generate(r,tests,cap=geo.CAP)
        fits[k]=dict(trained=trained,outputs=hx(raw[k]),bill=bill)
        print(k,trained,hx(raw[k]),round(time.monotonic()-tic,2),flush=True)
    put(out/"generations.json",raw)
    assert context(m,s,a)[3]==sig
    put(out/"sealed.json",dict(sig=sig,hashes=g.assets(out),job=job,initial=initial,meta=meta,fits=fits,
          seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated()),True)
def audit(histories,tests,meta,record,sig,raw):
    assert record["sig"]==sig and record["meta"]==meta
    assert set(raw)==set(NAMES)==set(record["fits"])
    padded=set()
    for k,fit in record["fits"].items():
        assert fit["trained"]!=record["initial"] and fit["outputs"]==hx(raw[k])
        assert len(raw[k])==len(tests)==1600
        l.checkbill(fit["bill"],histories[k]);padded.add(fit["bill"]["padded"])
    assert len(padded)==1
    n=sig["plan"]["step"]-1
    for key in ("loss","grad"):
        assert record["fits"]["Agree"]["bill"][key][:n]==record["fits"]["One"]["bill"][key][:n]
    return True
def verify(job,m,s,a):
    v=context(m,s,a);sig=v[3]
    out=c.folder(1127,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["hashes"]==g.assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    histories,tests,meta=prepare(tk,*v)
    raw=read(out/"generations.json")
    assert audit(histories,tests,meta,seal,sig,raw)
    panels={};done={}
    for k,seq in raw.items():
        tab,tx=geo.maps.collect(tk,*v[1],{"Dual":tests},{"Dual":seq})
        panels[k]=tab["Dual"]
        for key,x in tx.items():assert done.setdefault(key,x)==x
    geo.receipt.register(out,1127,job,m,s,a,dict(panels=panels,meta=meta,initial=seal["initial"],
             fits=seal["fits"],seconds=seal["seconds"],device=read(out/"environment.json")["device"]),done)
def pre(m):
    common={};ids=set()
    for a in ORDERS:
        v=context(m,SEED,a)
        histories,tests,meta=prepare(q.r.CachedSize(c.get_tokenizer(m)),*v)
        assert common.setdefault("tests",hx(tests))==hx(tests)
        for name in NAMES:
            assert hx(histories[name]) not in ids
            ids.add(hx(histories[name]))
            if name!="Fresh":
                x=meta["records"][name]["original"]
                assert common.setdefault(name,x)==x
    assert len(ids)==16
    print("passed",m,len(ids),flush=True)
if __name__=="__main__":{"lock":lock,"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
