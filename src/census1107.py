"""Finite census of one-exchange histories. Each fit starts at the same saved adapter."""
import os,sys,time,sqlite3
from pathlib import Path
import single1106 as t
from single1106 import f,rule,hx,c,put,sha,read,br,q,l,geo,ap,color,ROOT,MODELS
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1107_pre.md"
PROOF=c.P/"1106/locked.json"
SEED="106601"
def frame(z,data,s):
    assert s==SEED
    task=data[0]["practice"]
    plan=z["groups"][z["task"]];kept=plan["kept"]
    ix=rule.selected(z,s)
    assert len(kept)==len(ix)==249
    full=[i for i in ix if all(z["masks"][t.SOURCE][i])]
    assert len(full)==229 and 107 in full
    assert all(z["masks"][t.SOURCE][i][0] and z["masks"][t.SOURCE][i][3] for i in kept)
    assert all(task[i]["key"]==z["design"]["keys"][i] for i in kept)
    out={i:dict(index=i,step=ix.index(i)//4+1,slot=ix.index(i)%4,key=task[i]["key"],
          edit=task[i]["edit"],area=task[i]["area"],old=task[i]["old"],new=task[i]["new"]) for i in full}
    strat=[]
    for edit in geo.d.EDITS:
        ys=[i for i in full if i!=107 and task[i]["edit"]==edit]
        assert len(ys)>6
        for b in range(6):
            window=[i for j,i in enumerate(ys) if j*6//len(ys)==b]
            strat.append(min(window,key=lambda i:hx(["1107 stratified",task[i]["key"]])))
    assert len(set(strat))==24 and 107 not in strat
    rest=sorted(set(full)-{107}-set(strat),key=lambda i:hx(["1107 remainder",task[i]["key"]]))
    assert len(rest)==204
    order=strat+rest
    blocks=[[-1,107,-1,107]]+[order[b:b+6] for b in range(0,228,6)]
    assert len(blocks)==39 and sorted(order+[107])==sorted(full)
    out[-1]=dict(index=-1,step=0,slot=-1,key="Min",edit="none")
    return {"P%02d"%j:block for j,block in enumerate(blocks)},out
def context(m,s,a):
    z,data,w,sig,texts=t.setup(m,s,"G_One")
    spec=read(PROOF)
    assert all(sha(ROOT/p)==x for p,x in spec["pins"].items())
    assert spec["domains"]["G"]["policies"]["Max"]["crossings"]==229
    blocks,units=frame(z,data,s)
    assert a in blocks and (m in ("gr8","olmo13") or int(a[1:])<=4)
    sig.update(study=1107,arm=a,block=blocks[a],selection=hx(blocks),census=hx(list(units.values())))
    sig["files"].update(c.pins([HERE,DOC,PROOF]))
    return z,data,w,sig,texts,units
def select(z,texts,i):
    plan=z["groups"][z["task"]]
    vs=[int(k==i) for k in plan["kept"]]
    assert sum(vs)==int(i!=-1) and t.assignment(z,t.SOURCE,vs)==vs
    literal,order=t.check_text(z,texts[t.SOURCE],vs)
    changed={**plan,"preferred":vs,"assignment":{**plan["assignment"],t.SOURCE:vs}}
    return {**z,"groups":{**z["groups"],z["task"]:changed}},dict(literal=literal,observed_prompts=order)
def prepare(tk,z,texts,data,s):
    u,tests,common=t.bank(tk,z,s,data)
    ref,info=t.direct(u,z,texts,s,"Min")
    other,_=rule.prepare(u,z,s,"olmo7")
    assert ref==other
    assert len(tests["Dual"])==1600 and len(ref)==63
    checks={k:info[k] for k in ("literal","hist","targets","physical","full_order","answers","unique","n")}
    checks.update(cost=l.summarize(ref),base=hx(ref),inputs=common["tests"]["Dual"])
    return u,ref,tests["Dual"],checks
def steps(z,texts,u,s,ref,checks,case):
    i=case["index"]
    new,cert=select(z,texts,i)
    rows,meta=rule.prepare(u,new,s,t.SOURCE)
    meta.update(cert)
    assert meta["failed"]==0 and meta["paired"] and meta["conversion"]==int(i!=-1)
    assert all(v==meta[k] for k,v in checks.items() if k not in ("base","cost","inputs"))
    assert l.summarize(rows)==checks["cost"]
    diffs=[(j+1,k) for j,(x,y) in enumerate(zip(rows,ref,strict=True))
            for k,(a,b) in enumerate(zip(x,y,strict=True)) if a!=b]
    assert diffs==([] if i==-1 else [(case["step"],4*case["slot"]+j) for j in range(4)])
    assert all(a[:3]==b[:3] for x,y in zip(rows,ref,strict=True) for a,b in zip(x,y,strict=True))
    if i in (-1,107):assert rows==t.direct(u,z,texts,s,"One" if i==107 else "Min")[0]
    return rows,dict(case=case,steps=hx(rows),assignment=meta["assign"],selected=cert["observed_prompts"])
def pre(m):
    z,data,w,sig,texts,units=context(m,SEED,"P00")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    u,ref,tests,checks=prepare(tk,z,texts,data,SEED)
    blocks,_=frame(z,data,SEED);unique=set()
    for i in units:
        new,cert=select(z,texts,i)
        assert cert["literal"]==checks["literal"]
        unique.add(cert["observed_prompts"])
    assert len(unique)==230
    for i in [-1,107,*blocks["P01"],*blocks["P04"],*blocks["P38"]]:
        steps(z,texts,u,SEED,ref,checks,units[i])
    print("passed",m,sig["selection"],len(unique),checks,len(tests),blocks["P01"],flush=True)
def assets(out):return c.pins([out/"environment.json",out/"generations.json"])
def run(m,s,a):
    import torch
    start=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    z,data,w,sig,texts,units=context(m,s,a)
    assert not c.dest(1107,m,s,a).exists()
    out=c.folder(1107,m,s,a,job);out.mkdir(exist_ok=False)
    eng=br.init(m,s,out,w);initial=color.initial(eng)
    u,ref,tests,checks=prepare(q.r.CachedSize(eng.tok),z,texts,data,s)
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
    out=c.folder(1107,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    u,ref,tests,checks=prepare(tk,z,texts,data,s)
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
    c.certify(out,c.dest(1107,m,s,a),body,job,dict(executed=tx))
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
