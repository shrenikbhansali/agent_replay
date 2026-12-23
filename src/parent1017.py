"""Acquire a ticketing call policy without any label that changes an existing role value."""
import os,sys,time,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import split1016 as d
import rehearse957 as old
from rehearse957 import q,br,c,l,ap,ROOT,hx,read,put,sha,CAP,parse,dump
DOC=ROOT/"notes/1017_pre.md"
assert CAP==160
def files(m):
    old.register(m)
    return [Path(__file__),DOC,Path(old.__file__),*br.files(m),d.MAN]
def context(m,s,a):
    pins={**d.pins(),**c.pins(files(m))}
    assert a=="B" and m in l.MODELS and 101701<=int(s)<=101710
    docs=d.checked()
    assert len(docs["Practice"])==1024 and len(docs["Teach"])==512
    assert all(d.no_change(x) for k in ("Practice","Teach") for x in docs[k])
    return docs,dict(files=pins,model=m,seed=s,arm=a,order=list(range(4)))
def stage(data,s,order,i):
    group=sorted(data["Teach"],key=lambda x:hx(["1017teach",s,x["key"]]))
    now=group[128*i:128*(i+1)]
    earlier=[x for j in range(i) for x in sorted(group[128*j:128*(j+1)],
                   key=lambda x:hx(["1017bank",s,x["key"]]))[:8]]
    replay=[];assert len(earlier)==i*8
    if i:
        while len(replay)<128:
            salt=len(replay)
            replay.extend(sorted(earlier,key=lambda x:hx(["1017review",s,i,salt,x["key"]])))
    n=2 if i else 4
    return [[(x["key"],d.prompt(x),d.target(x),1.) for x in now[j:j+n]+replay[j:j+n]] for j in range(0,128,n)]

def collection(tk,docs):
    seqs=l.inputs(tk,[d.prompt(x) for x in docs["Practice"]])
    assert len(seqs)==1024 and max(map(len,seqs))+CAP<=4096
    return seqs
def select(tk,docs,indices,gens,s):
    assert len(gens)==len(indices)==len(docs["Practice"])
    accepted=[];bits=[];method=0
    for x,y in zip(docs["Practice"],gens,strict=True):
        status=l.answer(tk,y,cap=CAP)
        a,u=parse(status)
        method+=int(a==x["action"] and u is not None)
        ok=a==x["action"] and u is not None and dump(u)==dump(x["args"])
        bits.append(int(ok))
        if ok:
            assert status["stopped"] and not status["special"] and all(isinstance(z,str) for z in u.values())
            assert d.no_change(x) and x["role"] in u and x["role"] in x["study"]["checks"]
            accepted.append((x,d.serial(a,u)))
    accepted.sort(key=lambda row:hx(["1017ok",s,row[0]["key"]]))
    targets=[(x["key"],y) for x,y in accepted]
    assert len(accepted)==sum(bits)
    return accepted,dict(seed=s,accepted=len(accepted),observed=len(bits),by_service=dict(Counter(x["action"] for x,y in accepted)),
        field=dict(Counter(x["role"] for x,y in accepted)),prior=sum(x["role"] in x["before"] for x,y in accepted),
        hidden=sum(bool(x["study"]["silent"]) for x,y in accepted),bits=bits,method=method,targets=hx(targets),
        inp=sum(map(len,indices)),out=sum(map(len,gens)))

def assets(folder):return c.pins([folder/k for k in ["environment.json","parent.safetensors","generations.json"]])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    docs,sig=context(m,s,a)
    assert not c.dest(1017,m,s,a).exists()
    folder=c.folder(1017,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=l.init(m,s,folder)
    bills=[];steps=[]
    for i,dom in enumerate(sig["order"]):
        rows=l.tokenize(engine.tok,stage(docs,s,sig["order"],i))
        steps.append(hx(rows))
        bills.append(l.train(engine,rows))
        print("stage",i,dom,len(rows),round(np.mean(bills[-1]["loss"]),4),round(time.monotonic()-t0,2),flush=True)
    ap.core.save(engine,folder/"parent.safetensors")
    t1=time.monotonic()
    inputs=collection(engine.tok,docs)
    put(folder/"generations.json",l.generate(engine,inputs,cap=CAP))
    assert context(m,s,a)[1]==sig
    put(folder/"sealed.json",dict(sig=sig,bills=bills,steps=steps,job=job,inputs=hx(inputs),hashes=assets(folder),
         seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    docs,sig=context(m,s,a)
    folder=c.folder(1017,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    assert len(z["steps"])==len(z["bills"])==len(sig["order"])==4
    tk=q.r.CachedSize(c.get_tokenizer(m))
    cost=[]
    for i,bill in enumerate(z["bills"]):
        rows=l.tokenize(tk,stage(docs,s,sig["order"],i))
        assert hx(rows)==z["steps"][i];l.checkbill(bill,rows)
        cost.append(dict(**l.summarize(rows),padded=bill["padded"]))
    ids=collection(tk,docs)
    assert hx(ids)==z["inputs"]
    items,stat=select(tk,docs,ids,read(folder/"generations.json"),s)
    result=dict(model=m,seed=s,arm=a,order=sig["order"],cost=cost,collect=stat,ids=z["inputs"],
                seconds=z["seconds"],prep_train_s=z["prep_train_s"],peak=z["peak"])
    print("accepted",m,stat["accepted"],stat["by_service"],flush=True)
    c.certify(folder,c.dest(1017,m,s,a),result,job)

def verified(m,s):
    docs,sig=context(m,s,"B")
    cert=c.dest(1017,m,s,"B")/"checked.json";j=read(cert)
    folder=c.folder(1017,m,s,"B",j["gpu"])
    assert j["sealed"]==sha(folder/"sealed.json") and j["summary"]==sha(cert.with_name("summary.json"))
    z=read(folder/"sealed.json")
    assert z["job"]==j["gpu"] and z["sig"]==sig and z["hashes"]==assets(folder)
    return docs,folder,[cert,cert.with_name("summary.json"),folder/"sealed.json"]

def pre(m,s="101701"):
    docs,sig=context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for i in range(4):
        rows=l.tokenize(tk,stage(docs,s,sig["order"],i))
        print(m,i,l.summarize(rows),flush=True)
    ids=collection(tk,docs)
    answers=[d.target(x) for x in docs["Practice"]]
    gens=[a+[tk.eos_token_id] for a in tk(answers,add_special_tokens=False).input_ids]
    assert max(map(len,gens))<CAP
    items,stat=select(tk,docs,ids,gens,s)
    assert stat["accepted"]==len(answers)
    print(m,"passed",len(items),max(map(len,ids)),max(map(len,gens)),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
