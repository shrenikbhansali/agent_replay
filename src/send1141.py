"""Replay 1138 step for step and collect a new stream before training independent recipients."""
from pathlib import Path
import os,sys,time,sqlite3
import numpy as np
import arrays1137 as f
from arrays1137 import c,l,br,q,st,ROOT,origin,sha,read,hx,put,SEED,maps,color,d,receipt,ORDERS
from maps1066 import server
HERE=Path(__file__).resolve()
EXPT=ROOT/"notes"
DOC=[EXPT/("%d_pre.md"%k) for k in (1141,1142,1143)]
FIVE=c.P/"1138/five.json"
MODELS=("o37","gr8","olmo7","phi14","olmo13")
PAIRS=tuple((t,m) for t in MODELS for m in MODELS if t!=m)
ADJ=tuple((t,m) for t,m in PAIRS if (MODELS.index(t)-MODELS.index(m))%5 in (1,4))
KIN={"o37","olmo13","olmo7"}
def across(t,m):
    return t!=m and not {t,m}.issubset(KIN)
assert len(PAIRS)==20 and len(ADJ)==10
assert [sum(across(*pair) for pair in a) for a in (PAIRS,ADJ)]==[14,8]
def streams(task):
    data=task["practice"]
    keys=[x["key"] for x in data]
    assert len(keys)==len(set(keys))==256 and not any(x["dual"] for x in data)
    for panel in ("wave","Dual","teach","Single"):
        assert set(keys).isdisjoint(x["key"] for x in task[panel])
    assert ORDERS==("FF","FR","RF","RR")
    order=sorted(range(256),key=lambda j:hx([1142,"order",keys[j]]))
    attempt=[int(hx([1141,"attempt",key]),16)%16 for key in keys]
    return dict(keys=keys,order=order,attempt=attempt)
def context(m,s,a):
    assert m in MODELS and s==SEED and a in ("E","O")
    role="Named"+a
    task,ref,tables,prev=f.context(1138,m,s,role)
    pins={**prev["files"],**c.pins([HERE,FIVE,*DOC])}
    data=read(FIVE)
    assert set(data["students"])==set(MODELS) and data["role"]=="Named"
    older=st.check(1138,m,s,role,pins)
    for k in (c.dest(1138,m,s,role)/t for t in ("summary.json","checked.json")):
        key=str(k.relative_to(ROOT));assert pins[key]==data["pins"][key]
    orig=data["checks"][m]["arms"][a]
    assert read(c.dest(1138,m,s,role)/"checked.json")["gpu"]==orig["gpu"]
    assert older["steps"]==orig["steps"] and older["trained"]==orig["trained"]
    source=dict(steps=older["steps"],initial=older["initial"],trained=older["trained"],
                device=orig["device"],padded=older["padded"],gpu=orig["gpu"],cost=older["details"]["cost"])
    return task,ref,tables,prev,dict(model=m,seed=s,arm=a,files=pins,original=source,stream=streams(task))
def design(tk,task):
    seq=d.sequence(task,"practice")
    assert len(seq)==1024 and [cur*2+p for _,w,cur,p in seq]==list(range(4))*256
    targets=[hx(d.form(d.intended(x,w,cur))) for x,w,cur,p in seq]
    ids={};meta={};digest=None
    for o in ORDERS:
        prompts=[origin.changed(r,"Named",o) for r in seq]
        y=ids[o]=l.inputs(tk,prompts)
        h=hx([sorted(v) for v in y])
        if digest is None:digest=h
        assert digest==h and max(map(len,y))+maps.CAP<=4096
        meta[o]=dict(inputs=hx(y),prompts=list(map(hx,prompts)),total=sum(map(len,y)))
    assert len({tuple(row) for v in ids.values() for row in v})==4096
    return ids,dict(targets=targets,forms=meta,hist=digest)
def prepare(tk,task,ref,tables,prev,sig):
    rows,info=f.assign(f.bank(1138,tk,task,tables,prev["plan"]),tables,prev)
    base=sig["original"]
    assert hx(rows)==base["steps"] and info["cost"]==base["cost"]
    ids,plan=design(tk,task)
    return rows,ids,plan
def select(tk,task,answers,panel):
    labels=panel["grades"]["exact"]
    ids=[];canonical=[];n=0
    assert len(answers)==1024 and len(labels)==256
    for j,((x,w,cur,prev),tokens) in enumerate(zip(d.sequence(task,"practice"),answers,strict=True)):
        v=maps.valid(tk,tokens);ex=d.intended(x,w,cur)
        success=bool(labels[j//4][j%4])
        assert success==(v==ex) and panel["transactions"][j]==server.signature(cur,v)
        if success:
            assert panel["grades"]["pixel"][j//4][j%4]==1 and tokens[-1]==tk.eos_token_id
            raw=l.answer(tk,tokens,cap=maps.CAP)
            assert raw["stopped"] and not raw["special"]
            cand=raw["text"];truth=d.form(ex)
            ids.append(hx(cand));canonical.append(hx(truth));n+=int(cand!=truth)
        else:ids.append("");canonical.append("")
    assert hx(answers)==panel["outputs"]
    return dict(labels=labels,n=sum(map(sum,labels)),literal=ids,canonical=canonical,changed=n)
def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    v=context(m,s,a);sig=v[-1];base=sig["original"]
    assert not c.dest(1141,m,s,a).exists()
    out=c.folder(1141,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,None);initial=color.initial(r)
    assert initial==base["initial"] and read(out/"environment.json")["device"]==base["device"]
    rows,ids,design0=prepare(q.r.CachedSize(r.tok),*v)
    start=time.monotonic();bill=l.train(r,rows);trained=color.initial(r);finish=time.monotonic()
    print("replay",m,a,trained,base["trained"],flush=True)
    assert initial!=trained==base["trained"] and bill["padded"]==base["padded"]
    raw={}
    for o in ORDERS:
        raw[o]=l.generate(r,ids[o],cap=maps.CAP)
        print(m,a,o,len(raw[o]),round(time.monotonic()-tic,2),flush=True)
    assert trained==color.initial(r)
    put(out/"generations.json",raw)
    assert context(m,s,a)[-1]==sig
    put(out/"sealed.json",dict(job=job,sig=sig,initial=initial,trained=trained,bill=bill,
          steps=hx(rows),design=design0,hashes=maps.assets(out,False),seconds=time.monotonic()-tic,
          train=finish-start,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    v=context(m,s,a);sig=v[-1];task,ref=v[:2];base=sig["original"]
    out=c.folder(1141,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==maps.assets(out,False)
    assert read(out/"environment.json")["device"]==base["device"]
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,info=prepare(tk,*v)
    assert seal["design"]==info and seal["steps"]==hx(rows)==base["steps"]
    for k in ("initial","trained"):assert seal[k]==base[k]
    l.checkbill(seal["bill"],rows)
    assert seal["bill"]["padded"]==base["padded"]
    raw=read(out/"generations.json");assert set(raw)==set(ORDERS)
    panels={};images={};selection={}
    for o in ORDERS:
        tab,render=maps.collect(tk,task,ref,dict(practice=ids[o]),dict(practice=raw[o]))
        for k,v0 in render.items():assert images.setdefault(k,v0)==v0
        panels[o]=tab["practice"]
        selection[o]=select(tk,task,raw[o],panels[o])
    body=dict(design=info,panels=panels,selection=selection,stream=sig["stream"],
              **{k:seal[k] for k in ("initial","trained","steps","seconds","train")})
    receipt.register(out,1141,job,m,s,a,body,images)
def history(m,a,pins,recheck=False):
    task,ref,tables,prev,sig=context(m,SEED,a)
    pins.update(sig["files"]);base=sig["original"]
    z=st.check(1141,m,SEED,a,pins)
    proof=read(c.dest(1141,m,SEED,a)/"checked.json")
    out=c.folder(1141,m,SEED,a,proof["gpu"]);label=out/"sealed.json";seal=read(label)
    assert proof["sealed"]==sha(label) and seal["job"]==proof["gpu"] and seal["sig"]==sig
    assert proof["registration"]==c.pins([receipt.HERE,receipt.DOC])
    assert seal["hashes"]==maps.assets(out,False) and seal["design"]==z["design"]
    assert seal["sig"]["stream"]==z["stream"]==streams(task)
    for k in ("initial","trained","steps"):assert z[k]==base[k]==seal[k]
    assert read(out/"environment.json")["device"]==base["device"]
    log=out/("executed_"+proof["cpu"]+".json")
    assert proof["executed"]==z["executed"]==c.pins([log])
    pins.update(proof["registration"]);pins.update(seal["hashes"]);pins.update(c.pins([label,log]))
    if recheck:
        tk=q.r.CachedSize(c.get_tokenizer(m));ids,design0=design(tk,task)
        assert design0==z["design"]
        raw=read(out/"generations.json");images=read(log)
        assert {e for panel in z["panels"].values() for e in panel["transactions"] if e}==set(images)
        assert z["calls"]==len(images)
        for o in ORDERS:
            tab=z["panels"][o]
            assert select(tk,task,raw[o],tab)==z["selection"][o]
            for i,(x,w,cur,prev) in enumerate(d.sequence(task,"practice")):
                v=maps.valid(tk,raw[o][i]);u=server.scores(x,w,cur,prev,v,images,ref)
                assert all(tab["grades"][k][i//4][i%4]==val for k,val in u.items())
    return task,ref,z
def pre(*models):
    for m in models:
        tk=q.r.CachedSize(c.get_tokenizer(m));previous=None
        for a in ("E","O"):
            v=context(m,SEED,a)
            task,ref=v[:2];rows,ids,info=prepare(tk,*v)
            assert (previous is None or info==previous)
            previous=info
            print(m,a,hx(rows),v[-1]["original"]["device"],flush=True)
        truth=[d.form(d.intended(x,w,cur)) for x,w,cur,prev in d.sequence(task,"practice")]
        raw=[tk.encode(y,add_special_tokens=False)+[tk.eos_token_id] for y in truth]
        tab,renders=maps.collect(tk,task,ref,dict(practice=ids["FF"]),dict(practice=raw))
        test=select(tk,task,raw,tab["practice"])
        assert test["literal"]==info["targets"] and test["n"]==1024 and not test["changed"]
        print("passed",m,np.bincount(streams(task)["attempt"],minlength=16),flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

