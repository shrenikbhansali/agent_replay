"""Study 992. Controlled dependence on old role names in an otherwise useful state."""
import os,sys,time,itertools,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import parent991 as p
import carry981 as t
from parent991 import d,r,c,ap,br,l,read,put,q,hx,sha,dump,CAP,ROOT
DOC=ROOT/"notes/992_pre.md"
GRID=list(itertools.product("HA",repeat=3))
BASE={"B","Repeat","Once","OnceMatch"}
ENDPOINTS={"Agreement":(0,0),"Methods":(1,0),"Fields":(0,1),"Conflict":(1,1)}
DOSE={"Independent":.5,"Tenth":.1,"Quarter":.25}
ARMS=BASE|set(ENDPOINTS)|set(DOSE)|{"All"}
def context(m,s,a):
    assert a in ARMS
    docs,folder,proof=p.verified(m,s)
    parent=folder/"parent.safetensors"
    bundle=r.checked("A")
    src={**d.pins(),**c.pins([*p.files(m),*proof,parent,folder/"generations.json",DOC,Path(__file__),Path(t.__file__)])}
    return docs,folder,parent,bundle,dict(model=m,seed=s,arm=a,files=src)

def prompt(x,m,verb,keys):
    if verb==keys:return d.prompt(x,m,verb)
    service=x["service"]
    call=d.form(service,x["before"],keys)
    old=d.method(service,keys);assert call.startswith(old+" ")
    suffix=call[len(old):]
    before=d.prompt(x,m,keys)
    assert before.count("Previous state:\n"+call)==1
    return before.replace("Previous state:\n"+call,"Previous state:\n"+d.method(service,verb)+suffix)
def weights(a):
    out=[]
    for m,verb,keys in GRID:
        diff=(int(verb!=m),int(keys!=m))
        if a in ENDPOINTS:w=.5*int(diff==ENDPOINTS[a])
        elif a in DOSE:w=0. if verb!=keys else .5*(DOSE[a] if m!=verb else 1-DOSE[a])
        else:assert a=="All";w=.125
        out.append(w)
    assert abs(sum(out)-1)<1e-10
    for j in range(3):
        for v in "HA":assert abs(sum(w for k,w in zip(GRID,out) if k[j]==v)-.5)<1e-10
    return out

def encode(items,s,a):
    assert a in ARMS-{"B"}
    menus=["H","A"]
    # Deterministic count balance in the one-view controls.
    left=set(sorted([x["key"] for x,u in items],key=lambda k:hx(["992one",s,k]))[:len(items)//2])
    ab=[];steps=[];census=Counter()
    for j in range(0,len(items),4):
        step=[]
        for x,u in items[j:j+4]:
            k=x["key"]
            targets={m:d.form(x["service"],u,m) for m in menus}
            assert d.grade(x,r.parse_text(targets["H"]))["exact"]
            ab.append((k,targets))
            if a in BASE:
                m="H" if a=="Repeat" or k in left else "A"
                e=("HA"[int(m=="H")]) if a=="Once" else m
                if a=="Once":assert e!=m
                rows=[((m,e,e),1.)]
            else:rows=list(zip(GRID,weights(a),strict=True))
            for (m,v0,u0),w in rows:
                key=m+v0+u0
                step.append((k+"_"+key,prompt(x,m,v0,u0),targets[m],w))
                if w>0:census[key]+=1
        steps.append(step)
    return steps,hx(ab),dict(census)

def compare(rows):
    lengths=[0,0];checks=0
    for step in rows:
        assert len(step)%8==0
        for i in range(0,len(step),8):
            seqs=step[i:i+8]
            assert len({tuple(x[1]) for x in seqs})==8
            assert all(row[0].endswith("".join(z)) for z,row in zip(GRID,seqs))
            assert len({tuple(z[2]) for z in seqs[:4]})==len({tuple(z[2]) for z in seqs[4:]})==1
            assert seqs[0][2]!=seqs[4][2]
            for j in range(3):assert abs(sum(z[3] for k,z in zip(GRID,seqs) if k[j]=="H")-.5)<1e-8
            target=Counter(seqs[0][1]+seqs[7][1])
            for j in (1,2,3):
                assert Counter(seqs[j][1]+seqs[7-j][1])==target
            for j in (1,2):lengths[j-1]+=len(seqs[0][j])+len(seqs[7][j])
            checks+=1
    return dict(twice_input=lengths[0],twice_output=lengths[1],verified=checks)

def verify_items(tk,docs,folder,s):
    ids=p.collection(tk,docs)
    accepted,stat=p.select(tk,docs,ids,read(folder/"generations.json"),s)
    cert=read(folder/"sealed.json")
    assert cert["inputs"]==hx(ids)
    proof=read(c.dest(991,cert["sig"]["model"],s,"B")/"summary.json")
    assert stat==proof["collect"]
    return accepted,stat

def trainset(tk,items,s,a):
    if a=="B":return [],{}
    steps,targets,census=encode(items,s,a)
    rows=l.tokenize(tk,steps)
    assert len(steps)==(len(items)+3)//4
    details=compare(rows) if a not in BASE else {}
    common=hx([[(k,x,y) for k,x,y,w in step] for step in rows])
    return rows,dict(**details,targets=targets,nonzero_cells=census,common=common,step_hash=hx(rows))

def prep(tk,docs,folder,bundle,s,a):
    items,stat=verify_items(tk,docs,folder,s)
    rows,j=trainset(tk,items,s,a)
    ev=t.inputs(tk,bundle)
    return rows,ev,dict(collect=stat,**j,eval_hash=hx(ev))

def assets(folder,train):
    names=["environment.json","generations.json"]+(["adapter.safetensors"] if train else [])
    return c.pins([folder/k for k in names])
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,parent,bundle,sig=context(m,s,a)
    assert not c.dest(992,m,s,a).exists()
    folder=c.folder(992,m,s,a,job);folder.mkdir(exist_ok=False)
    model=br.init(m,s,folder,parent)
    rows,ev,details=prep(q.r.CachedSize(model.tok),docs,origin,bundle,s,a)
    print("selected",m,a,details["collect"]["accepted"],l.summarize(rows),flush=True)
    bill={}
    if rows:
        bill=l.train(model,rows)
        ap.core.save(model,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    put(folder/"generations.json",l.generate(model,ev,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=assets(folder,bool(rows)),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    docs,origin,parent,bundle,sig=context(m,s,a)
    folder=c.folder(992,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder,a!="B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,details=prep(tk,docs,origin,bundle,s,a)
    assert details==z["details"]
    if rows:l.checkbill(z["bill"],rows)
    else:assert a=="B" and z["bill"]=={}
    y=read(folder/"generations.json")
    assert len(y)==len(ev)
    raw=[l.answer(tk,k,cap=CAP) for k in y]
    result=t.analyze(bundle,"A",[r.parse(x) for x in raw])
    result.update(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),ids=details["eval_hash"],
          seconds=z["seconds"],prep_train_s=z["prep_train_s"],peak=z["peak"],padded=z["bill"].get("padded",0),
          stopped=sum(int(x["stopped"]) for x in raw),queries=len(y),inputs=sum(map(len,ev)),outputs=sum(map(len,y)))
    print(m,s,a,result["totals"],flush=True)
    c.certify(folder,c.dest(992,m,s,a),result,job)

def get(m,s,a):
    _,_,parent,_,sig=context(m,s,a)
    cert=c.dest(992,m,s,a)/"checked.json";z=read(cert)
    folder=c.folder(992,m,s,a,z["gpu"])
    assert z["sealed"]==sha(folder/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
    seal=read(folder/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==z["gpu"] and seal["hashes"]==assets(folder,a!="B")
    wt=folder/"adapter.safetensors" if a!="B" else parent
    return wt,[cert,folder/"sealed.json"]

def pre(m,s="99101"):
    docs,sig=p.context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items=[(x,d.teacher(x)) for x in docs["practice"]]
    for a in ("Agreement","Repeat","Once","OnceMatch"):
        rows,z=trainset(tk,items,s,a)
        if a=="Agreement":
            assert z["verified"]==744
            for policy in sorted(ARMS-BASE):
                w=weights(policy)
                alt=[[(k,x,y,w[j%8]) for j,(k,x,y,_) in enumerate(step)] for step in rows]
                assert compare(alt)=={k:z[k] for k in ("twice_input","twice_output","verified")}
        print(m,a,l.summarize(rows),flush=True)
    assert len(t.inputs(tk,r.checked("A")))==3600
    print(m,"passed",flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
