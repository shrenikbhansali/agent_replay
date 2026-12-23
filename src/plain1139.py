"""Uncurated approval logs under four attempts and one. No teacher calls are generated."""
from pathlib import Path
import sys,time,os,sqlite3
import numpy as np
import teacher1128 as u
from teacher1128 import c,l,br,q,st,ROOT,origin,sha,read,hx,put,SEED,maps,color,d,receipt,ORDERS,t,f,TEACHERS
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1139_pre.md"
LOCK=c.P/"1139/locked.json"
RULES=("Full","Unit","Once")
def make(tables):
    ds=tables["O"]["design"];keys=ds["keys"];targets=ds["targets"]
    assert len(set(keys))==len(keys)==128
    assert keys==tables["M"]["design"]["keys"] and targets==tables["M"]["design"]["targets"]
    indices=sorted(range(128),key=lambda i:hx([1139,"order",keys[i]]))
    order=[4*i+k for i in indices for k in range(4)]
    assert sorted(order)==list(range(512))
    attempt=np.asarray([int(hx([1139,"attempt",*divmod(i%4,2),keys[i//4]]),16)%4 for i in order])
    one=attempt[:,None]==np.arange(4)
    legal={};changed={}
    for k,tab in tables.items():
        tests=tab["selection"]
        allowed=np.asarray([[bool(tests["Named"+o]["literal"][i]) for o in ORDERS] for i in order])
        mod=np.asarray([[tests["Named"+o]["literal"][i]!=targets[i] for o in ORDERS] for i in order])
        assert all(tests["Named"+o]["canonical"][i] == (targets[i] if allowed[j,h] else "")
                   for j,i in enumerate(order) for h,o in enumerate(ORDERS))
        legal[k]=allowed;changed[k]=mod&allowed
    common=legal["M"].any(1)&legal["O"].any(1)
    assert int(common.sum())==509
    assert sorted(order[j] for j in np.flatnonzero(~common))==[205,465,466]
    step=16 if any(((allowed&one).reshape(64,-1).sum(1)==0).any() for allowed in legal.values()) else 8
    details={}
    for policy in RULES:
        parts={};bins=step if policy=="Once" else 8
        for k,y in legal.items():
            if policy=="Full":a=y.astype(float)
            if policy=="Once":a=(y&one).astype(float)
            if policy=="Unit":a=y*common[:,None]/np.maximum(1,y.sum(1)[:,None])
            nz=a>0
            assert np.all(nz<=y) and a.reshape(512//bins,-1).sum(1).min()>0
            if policy=="Unit":assert np.allclose(a.sum(1),common)
            assert (a>=0).all()
            parts[k]=dict(weights=a.tolist(),approved=int(nz.sum()),mass=round(float(a.sum()),7),
                questions=int(nz.any(1).sum()),changed=int((nz&changed[k]).sum()),steps=512//bins,
                cells=nz.reshape(128,4,4).sum(0).tolist(),
                totals=a.reshape(128,4,4).sum(0).round(8).tolist(),
                pair_answer=hx([[i,targets[i],round(float(a[j].sum()),8)] for j,i in enumerate(order)]))
        x,z=(np.asarray(parts[k]["weights"])>0 for k in "MO")
        details[policy]=dict(by_teacher=parts,decisions=int((x!=z).sum()),both=int((x&z).sum()),
              neither=int((~x&~z).sum())-(1536 if policy=='Once' else 0),overlap=int((x.any(1)&z.any(1)).sum()))
    assert [(v["approved"],v["changed"]) for v in details["Full"]["by_teacher"].values()]==[(1744,0),(1912,1)]
    assert len(set(t["pair_answer"] for t in details["Unit"]["by_teacher"].values()))==1
    return dict(order=order,keys=hx(keys),literal=hx([targets[i] for i in order]),rules=details,attempt=attempt.tolist())
def files():
    return c.pins([HERE,DOC,u.HERE,t.HERE,t.DOC,f.HERE,origin.HERE,origin.base.HERE,Path(st.__file__),Path(l.__file__)])
def lock():
    pins=files();task,ref,tables=u.history(pins,True);plan=make(tables)
    for rule,data in plan["rules"].items():
        print(rule,data["both"],data["decisions"],[(k,v["approved"],v["mass"],v["steps"],v["changed"]) for k,v in data["by_teacher"].items()],flush=True)
    st.export(LOCK,dict(job=os.environ["SLURM_JOB_ID"],pins=pins,plan=plan))
def context(m,s,a):
    assert m in u.STUDENTS and s==SEED and a[:-1] in RULES and a[-1] in TEACHERS
    pins=maps.files(m);pins.update(files());pins.update(c.pins([LOCK]))
    z=read(LOCK);assert all(sha(ROOT/k)==v for k,v in z["pins"].items())
    task,ref,tables=u.history(pins)
    plan=make(tables);assert z["plan"]==plan
    return task,ref,tables,dict(model=m,seed=s,arm=a,files=pins,plan=hx(plan))
def bank(tk,task,tables,plan):
    seq=d.sequence(task,"wave")
    lines=[];labels=[]
    for i in plan["order"]:
        r=seq[i];assert tuple(r[2:])==divmod(i%4,2)
        text=d.form(d.intended(*r[:3]));labels.append(hx(text))
        block=[]
        for o in ORDERS:
            prompt=origin.changed(r,"Named",o)
            for tab in tables.values():
                assert hx(prompt)==tab["design"]["plans"]["Named"+o]["prompts"][i]
                assert hx(text)==tab["design"]["targets"][i]
            block.append((str(i)+"_"+o,prompt,text,1.))
        lines.append(block)
    assert hx(labels)==plan["literal"]
    rows=l.tokenize(tk,lines)
    for block,y in zip(rows,labels,strict=True):
        assert len(set(tuple(sorted(p)) for k,p,s,w in block))==len(set(tuple(s) for k,p,s,w in block))==1
        out=l.answer(tk,block[0][2],cap=maps.CAP)
        assert hx(out["text"])==y and out["stopped"] and not out["special"]
    return rows
def assign(bank0,tables,plan,a):
    rule,teacher=a[:-1],a[-1]
    chosen=plan["rules"][rule]["by_teacher"][teacher]
    result=[];keep=[];masses=[]
    size=512//chosen["steps"]
    for j,(block,weights) in enumerate(zip(bank0,chosen["weights"],strict=True)):
        if j%size==0:result.append([])
        mass=0.
        for (key,p,y,_),w in zip(block,weights,strict=True):
            i,o=key.split("_");i=int(i)
            tab=tables[teacher]
            if w>0:
                assert tab["selection"]["Named"+o]["canonical"][i]==tab["design"]["targets"][i]
                assert rule!="Once" or ORDERS.index(o)==plan["attempt"][j]
                keep.append([key,w]);mass+=w
            result[-1].append((key,p,y,w))
        masses.append([i,tab["design"]["targets"][i],round(mass,8)])
    bill=l.summarize(result)
    assert bill["n"]==2048 and bill["nonzero"]==len(keep)==chosen["approved"]
    assert hx(masses)==chosen["pair_answer"] and np.isclose(bill["mass"],chosen["mass"])
    return result,dict(cost=bill,retained=hx(keep),masses=hx(masses),physical=hx(bank0),steps=chosen["steps"])
def prepare(tk,task,ref,tables,sig):
    plan=read(LOCK)["plan"];assert sig["plan"]==hx(plan)
    rows,info=assign(bank(tk,task,tables,plan),tables,plan,sig["arm"])
    ids,ptr,tests=u.prompts(tk,task)
    return rows,ids,ptr,dict(**info,tests=tests,eval=hx(ids),ptr=hx(ptr))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];tic=time.monotonic()
    v=context(m,s,a);sig=v[-1]
    assert not c.dest(1139,m,s,a).exists()
    out=c.folder(1139,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,None);initial=color.initial(r)
    rows,ids,ptr,info=prepare(q.r.CachedSize(r.tok),*v)
    start=time.monotonic();bill=l.train(r,rows);trained=color.initial(r);finish=time.monotonic()
    assert initial!=trained
    raw=[]
    for j in range(0,len(ids),1600):
        raw.extend(l.generate(r,ids[j:j+1600],cap=maps.CAP))
        print(m,a,len(raw),round(time.monotonic()-tic,2),flush=True)
    assert len(raw)==6400
    put(out/"predictions.json",raw);put(out/"pointers.json",ptr)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(sig=sig,job=job,hashes=origin.base.assets(out),initial=initial,trained=trained,
        steps=hx(rows),details=info,bill=bill,seconds=time.monotonic()-tic,train=finish-start,
        peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    v=context(m,s,a);sig=v[-1]
    out=c.folder(1139,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["hashes"]==origin.base.assets(out) and seal["job"]==job
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,ptr,info=prepare(tk,*v)
    assert info==seal["details"] and seal["steps"]==hx(rows) and ptr==read(out/"pointers.json")
    l.checkbill(seal["bill"],rows)
    raw=read(out/"predictions.json")
    assert len(raw)==len(ids)
    panels,images=origin.base.expand(tk,v[0],v[1],raw,ptr)
    body=dict(panels=panels,details=info,padded=seal["bill"]["padded"],
           **{k:seal[k] for k in ("steps","initial","trained","seconds","train")})
    receipt.register(out,1139,job,m,s,a,body,images)
def pre(m):
    task,ref,tables,sig=context(m,SEED,"FullM")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    plan=read(LOCK)["plan"]
    b=bank(tk,task,tables,plan)
    inputs,ptr,tests=u.prompts(tk,task)
    for rule in RULES:
        check={}
        for source in "MO":
            rows,meta=assign(b,tables,plan,rule+source)
            for k in ("n","inp","out","steps"):assert check.setdefault(k,meta["cost"][k])==meta["cost"][k]
            if rule=="Unit":assert check.setdefault("masses",meta["masses"])==meta["masses"]
    older=st.check(1128,m,SEED,"RandomM",{})
    assert older["details"]["eval"]==hx(inputs) and older["details"]["tests"]==tests
    print("passed",m,check,flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify,"lock":lock}[sys.argv[1]](*sys.argv[2:])
