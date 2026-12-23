"""Sequential standalone MultiWOZ acquisition. Success records one approved historical proposal."""
import os,sys,time,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import menu990 as d
from menu990 import r
import rehearse957 as old
from rehearse957 import q,br,c,l,ap,ROOT,hx,read,put,sha,CAP,parse,dump
DOC=ROOT/"notes/991_pre.md"
assert CAP==160

def files(m):
    old.register(m)
    return [Path(__file__),DOC,Path(old.__file__),*br.files(m),d.MANIFEST]
def context(m,s,a):
    pins={**d.pins(),**c.pins(files(m))}
    assert a=="B" and m in l.MODELS and 99101<=int(s)<=99110
    docs,_=d.checked()
    order=sorted(d.SERVICES,key=lambda u:hx(["991",s,u]))
    return docs,dict(files=pins,model=m,seed=s,arm=a,order=order)

def stage(data,s,order,i):
    service=order[i];past=order[:i];now=order[:i+1]
    incoming=sorted((x for x in data["teach"] if x["service"]==service),key=lambda x:hx(["991new",s,x["key"]]))
    bank=[x for x in data["archive"] if x["service"] in past]
    replay=[]
    if i:
        rep=0
        assert len(bank)==8*i
        while len(replay)<len(incoming):
            replay+=sorted(bank,key=lambda x:hx(["991replay",s,i,rep,x["key"]]))
            rep+=1
    n=2 if i else 4
    assert len(incoming)%n==0
    batches=[]
    for j in range(0,len(incoming),n):
        take=incoming[j:j+n]+replay[j:j+n]
        rows=[]
        for x in take:
            key=x["key"]
            rows.append((key,d.prompt(x,domains=now),d.form(x["service"],d.teacher(x),"H"),1.))
        assert len(rows)==4
        batches.append(rows)
    return batches

def collection(tk,docs):
    seqs=l.inputs(tk,[d.prompt(x) for x in docs["practice"]])
    assert len(seqs)==744 and max(map(len,seqs))+CAP<=4096
    return seqs

def select(tk,docs,indices,gens,s):
    assert len(gens)==len(indices)==len(docs["practice"])
    accepted=[];bits=[];items=Counter();grades=Counter()
    for x,y in zip(docs["practice"],gens,strict=True):
        status=l.answer(tk,y,cap=CAP)
        a,u=prop=parse(status)
        score=d.grade(x,prop)
        bits.append(int(score["exact"]))
        items[x["service"]]+=1
        grades.update(score)
        if score["exact"]:
            assert status["stopped"] and not status["special"]
            assert a and u and all(isinstance(v,str) for v in u.values())
            assert a==d.method(x["service"],"H") and set(u)<=set(d.fields(x["service"],"H"))
            accepted.append((x,u))
    accepted.sort(key=lambda e:hx(["991verify",s,e[0]["key"]]))
    targets=[(x["key"],u) for x,u in accepted]
    assert len(accepted)==sum(bits)
    return accepted,dict(seed=s,accepted=len(accepted),observed=len(bits),by_service=dict(Counter(x["service"] for x,u in accepted)),
        n=dict(items),bits=bits,metrics=dict(grades),targets=hx(targets),inp=sum(map(len,indices)),out=sum(map(len,gens)))

def assets(folder):return c.pins([folder/k for k in ["environment.json","parent.safetensors","generations.json"]])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    docs,sig=context(m,s,a)
    assert not c.dest(991,m,s,a).exists()
    folder=c.folder(991,m,s,a,job);folder.mkdir(exist_ok=False)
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
    folder=c.folder(991,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    assert len(z["steps"])==len(z["bills"])==len(sig["order"])==5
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
    c.certify(folder,c.dest(991,m,s,a),result,job)

def verified(m,s):
    docs,sig=context(m,s,"B")
    cert=c.dest(991,m,s,"B")/"checked.json";j=read(cert)
    folder=c.folder(991,m,s,"B",j["gpu"])
    assert j["sealed"]==sha(folder/"sealed.json") and j["summary"]==sha(cert.with_name("summary.json"))
    z=read(folder/"sealed.json")
    assert z["job"]==j["gpu"] and z["sig"]==sig and z["hashes"]==assets(folder)
    return docs,folder,[cert,cert.with_name("summary.json"),folder/"sealed.json"]

def pre(m,s="99101"):
    docs,sig=context(m,s,"B")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for i in range(5):
        rows=l.tokenize(tk,stage(docs,s,sig["order"],i))
        print(m,i,sig["order"][i],l.summarize(rows),flush=True)
    ids=collection(tk,docs)
    answers=[d.form(x["service"],d.teacher(x),"H") for x in docs["practice"]]
    gens=[a+[tk.eos_token_id] for a in tk(answers,add_special_tokens=False).input_ids]
    assert max(map(len,gens))<CAP
    items,stat=select(tk,docs,ids,gens,s)
    assert stat["accepted"]==744
    print(m,"passed",max(map(len,ids)),max(map(len,gens)),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
