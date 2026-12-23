"""Test whether pairwise difficulty or observable text identifies consequential exchanges."""
import os,sys,time,sqlite3
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import surprise1046 as meter
from surprise1046 import lit,f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP
DOC=ROOT/"notes/1047_pre.md"
ARMS=("Hard","Easy","Random","Shown","Wrong","Names","Other","Quarter","RandomQuarter","WithinHard","WithinEasy")

def context(m,s,a):
    assert a in ARMS
    b,w,book,d,folder,files=meter.verify_source(m,s)
    return b,w,book,(d,folder),dict(model=m,seed=s,arm=a,files={**files,**c.pins([Path(__file__),DOC])})

def rank(s,scores,a):
    assert a in ARMS
    n=len(scores);assert n>=2
    size=n//(4 if "Quarter" in a else 2)
    def tie(i):return hx(["1030half",s,[r0["key"] for r0 in scores[i]["records"]]])
    def cost(i):
        t=scores[i];delta=t["delta"]
        if a=="Shown":return t["relevant"]
        if a=="Names":return delta["method"]+delta["field"]
        if a=="Wrong":return delta["wrong"]
        if a=="Other":return delta["other"]
        if a.startswith("Random"):return 0
        return delta["nll"]
    def key(i):return (-cost(i),tie(i))
    seq=sorted(range(n),key=key)
    assert len(set(tie(i) for i in seq))==n
    if a.startswith("Within"):
        by_step=defaultdict(list)
        for i in seq:by_step[scores[i]["step"]].append(i)
        assert max(map(len,by_step.values()))<=2
        return sorted(group[-1 if a=="WithinEasy" else 0] for group in by_step.values() if len(group)==2)
    return sorted(seq[-size:] if a=="Easy" else seq[:size])

def package(tk,b,book,source,m,s):
    d,folder=source
    measured=read(c.dest(1046,m,s,"NLL")/"summary.json")
    rows,items,details=meter.design(tk,b,book,d,m,s)
    assert details==measured["details"]
    scores=meter.score(rows,items,read(folder/"generations.json"))
    assert scores==measured["pairs"]
    evidence=lit.logs(tk,b,book,d,m,s)("One")
    orders,logs,_=evidence
    original,old=lit.trainset(tk,evidence,s,"Replay")
    traded,new=lit.trainset(tk,evidence,s,"Block")
    assert details["observed"]==old and details["exchange"]==new
    order,swaps=lit.batches(orders,s)
    assert len(order)==sum(map(len,original))
    for (i,j),record in zip(swaps,scores,strict=True):
        assert (i,j)==(record["left"],record["right"])
        assert all(orders[k]["key"]==z["key"] for k,z in zip((i,j),record["records"],strict=True))
    def mix(a):
        chosen=rank(s,scores,a)
        active={p0 for t in chosen for p0 in swaps[t]}
        assert len(active)==2*len(chosen)
        steps=[];moved=0;per=[]
        for pos,(before,after) in enumerate(zip(original,traded,strict=True)):
            outgoing=[];old_examples=[];new_examples=[]
            for sub,(x,y) in enumerate(zip(before,after,strict=True)):
                i=order[4*pos+sub]
                assert x[0]==y[0]==orders[i]["key"] and x[2:]==y[2:]
                outgoing.append(y if i in active else x)
                old_examples.append(logs[i]["examples"])
                new_examples.append(logs[i]["examples"])
            count=0
            for idx in chosen:
                if scores[idx]["step"]==pos:
                    i,j=swaps[idx];u=order.index(i)-4*pos;v0=order.index(j)-4*pos
                    assert 0<=u<len(before) and 0<=v0<len(before)
                    new_examples[u],new_examples[v0]=new_examples[v0],new_examples[u]
                    count+=1
            assert Counter(old_examples)==Counter(new_examples)
            assert Counter(tok for x in before for tok in x[1])==Counter(tok for x in outgoing for tok in x[1])
            assert sum(w!=z for w,z in zip(before,outgoing,strict=True))==2*count
            per.append(count);moved+=count*2;steps.append(outgoing)
        assert moved==len(active) and sum(per)==len(chosen)
        assert l.summarize(steps)==l.summarize(original)
        meta=dict(eligible=len(scores),chosen=chosen,by_step=per,score_hash=hx(scores),moved=moved,slots=moved*2,
                  mismatched=old["mismatched"]+moved*2,step_hash=hx(steps))
        assert old["mismatched"]+len(scores)*4==new["mismatched"]
        return steps,{**{k:old[k] for k in ("collect","targets","original","order","examples","emitted_tokens","offered")},**meta}
    return mix,evidence

def prep(tk,b,book,source,m,s,a):
    mix,_=package(tk,b,book,source,m,s)
    rows,z=mix(a)
    ev,info=lit.panel(tk,b)
    return rows,ev,info,dict(**z,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))

def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(1047,m,s,a).exists()
    folder=c.folder(1047,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,details=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),details["moved"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    gens={}
    for k,seqs in ev.items():
        gens[k]=l.generate(engine,seqs,cap=CAP)
        print(k,len(seqs),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,True),
             seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,book,source,sig=context(m,s,a)
    folder=c.folder(1047,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=prep(tk,b,book,source,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g=lit.grade(tk,y,b,info)
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],grades=g,
             inputs=sum(sum(map(len,w0)) for w0 in ev.values()),outputs=sum(sum(map(len,w0)) for w0 in y.values()))
    print(a,{k:round(np.mean(v)*100,2) for k,v in g.items()},flush=True)
    c.certify(folder,c.dest(1047,m,s,a),result,job)

def pre(m,s="94301"):
    b,w,book,source,sig=context(m,s,"Hard")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    mix,evidence=package(tk,b,book,source,m,s)
    allcost=[];selected={}
    for a in ARMS:
        rows,details=mix(a)
        if a=="Random":
            test,x=lit.trainset(tk,evidence,s,"Half")
            assert rows==test and all(details[k]==v0 for k,v0 in x.items() if k!="trade")
        allcost.append(l.summarize(rows))
        selected[a]=details["chosen"]
    assert all(x==allcost[0] for x in allcost)
    for a,b0 in (("Hard","Easy"),("WithinHard","WithinEasy")):
        assert not set(selected[a])&set(selected[b0]) and len(selected[a])==len(selected[b0])
    print(m,s,"passed",len(selected["Hard"]),len(selected["WithinHard"]),allcost[0],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

