"""A log-derived draft exercise. Vary when the two sources must be used together."""
import os,sys,time,sqlite3,json
from pathlib import Path
from collections import Counter
import numpy as np
import rehear1018 as z0
from rehear1018 import o,d,q,br,c,l,ap,ROOT,hx,read,put,sha,CAP,parse,dump,accepted,pairs,evaluation,testdocs,analyze,assets
DOC=ROOT/"notes/1022_pre.md"
# (short agreement, short conflict, redundant agreement, redundant conflict)
WEIGHTS=dict(Needed=(0,.5,.5,0),Redundant=(.5,0,0,.5),Independent=(.25,)*4,Stale=(0,.5,0,.5),Same=(.5,0,.5,0),
             ShortStale=(0,1,0,0),ShortSame=(1,0,0,0),LongStale=(0,0,0,1),LongSame=(0,0,1,0))
ALL=tuple(WEIGHTS)+("OneNeeded","OneRedundant","Observed")
REF=()
def context(m,s,a):
    assert a in ALL
    docs,folder,w,sig=z0.context(m,s,"Cross")
    return docs,folder,w,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins([Path(__file__),DOC])})
def label(k):
    return {"name.movie":"movie","name.theater":"theater","date.showing":"show date","location":"location",
           "description.other":"description","num.tickets":"number of tickets","time.preference":"preferred time",
           "time.showing":"show time","type.screening":"screening type","name.genre":"genre","name.person":"person",
           "review.critic":"critic review","date.release":"release date"}.get(k,k.replace("."," "))
def texts(row,s):
    x,t,v,other=row
    op,obj=parse(dict(text=t,stopped=True,special=False))
    k=x["role"];assert obj[k]==v and d.serial(op,obj)==t
    rest={a:y for a,y in sorted(obj.items()) if a!=k}
    if not rest:return
    fmt=int(hx(["1022request",s,x["key"]])[:8],16)%3
    short=[f"Please use {v} for the {label(k)}.",f"For the {label(k)}, I want {v}.",f"Can you make the {label(k)} {v}?"][fmt]
    # Exclude cues where all supposed silent arguments are exposed or confused with the changed value.
    other_values=[y for y in rest.values() if d.d.usable(y) and d.norm(y) not in {d.norm(v),d.norm(other)} and d.norm(y) not in d.norm(short)]
    if not other_values:return
    long=short+" My other details are "+", ".join(label(a)+" = "+y for a,y in rest.items())+"."
    def prior(z):
        return op+" "+json.dumps({k:z,**rest},separators=(",",":"),ensure_ascii=False)
    ps=[]
    for msg in (short,long):
        for old in (v,other):
            ps.append(d.prompt(dict(x,after=[("U",msg)]),prev=prior(old)))
    assert len(set(ps))==4
    return ps
def records(items,s):
    sample,basis=pairs(items,s)
    out=[]
    for j in range(0,len(sample),2):
        pair=[(*row,texts(row,s)) for row in sample[j:j+2]]
        if all(x[-1] is not None for x in pair):out.extend(pair)
    assert len(out)>1 and len(out)%2==0
    return out,basis
def prepare(tk,records):
    steps=[]
    for i in range(0,len(records),4):
        group=[]
        for x,t,v,other,ps in records[i:i+4]:
            for j,txt in enumerate(ps):
                group.append((x["key"]+"_"+str(j),txt,t,1.))
        steps.append(group)
    return l.tokenize(tk,steps)
def invariant(rows):
    for step in rows:
        assert len(step) in (8,16)
        for i in range(0,len(step),4):
            a,b,c,d=step[i:i+4]
            assert a[2]==b[2]==c[2]==d[2]
            assert Counter(a[1]+d[1])==Counter(b[1]+c[1])
            assert len({tuple(row[1]) for row in (a,b,c,d)})==4
        for i in range(0,len(step),8):
            for j in (0,2):
                k=i+j
                assert Counter(step[k][1]+step[k+4][1])==Counter(step[k+1][1]+step[k+5][1])
def assign(allrows,records,s,a):
    short=set(sorted(range(len(records)),key=lambda i:hx(["1022short",s,records[i][0]["key"]]))[:len(records)//2])
    out=[];count=np.zeros(4)
    for j,step in enumerate(allrows):
        group=[]
        for i in range(0,len(step),4):
            idx=j*4+i//4
            selected=step[i:i+4]
            if a.startswith("One"):
                col=int((idx in short)==(a=="OneNeeded"))+2*int(idx not in short)
                k,x,y,_=selected[col];group.append((k,x,y,1.));count[col]+=1
            else:
                wt=WEIGHTS[a]
                group.extend((k,x,y,float(w)) for (k,x,y,_),w in zip(selected,wt))
                count+=wt
        out.append(group)
    assert count.sum()==len(records)
    return out,count.tolist()
def trainset(tk,items,s,a):
    records0,basis=records(items,s)
    if a=="Observed":
        rows=l.tokenize(tk,[[(x["key"],d.prompt(x),t,1.) for x,t,v,other,ps in records0[i:i+4]]
                                for i in range(0,len(records0),4)])
        choice=[]
    else:
        allrows=prepare(tk,records0)
        invariant(allrows)
        rows,choice=assign(allrows,records0,s,a)
    assert l.summarize(rows)["mass"]==len(records0)
    act={n:sum(len(row[j])*row[3] for s0 in rows for row in s0) for n,j in (("input",1),("output",2))}
    info=dict(source=basis,n=len(records0),roles=dict(Counter(x["role"] for x,t,v,z,ps in records0)),
               actual_same=sum(x["action"]==x["prior"] for x,t,v,z,ps in records0),
               targets=hx([(x["key"],t) for x,t,v,z,ps in records0]),drafts=hx(records0))
    return rows,dict(coverage=info,common=hx([[(k,x,y) for k,x,y,w in step] for step in rows]),
                     weights=hx(rows),choice=choice,activated=act)
def prep(tk,docs,folder,m,s,a):
    items,stats=accepted(tk,docs,folder,m,s)
    rows,bill=trainset(tk,items,s,a)
    xs=testdocs(docs)
    ids,prefixes,data=evaluation(tk,xs)
    return rows,xs,ids,prefixes,dict(collect=stats,**bill,**data)
def assets(folder,train):
    names=["environment.json","generations.json"]+(["adapter.safetensors"] if train else [])
    return c.pins([folder/k for k in names])
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,w,sig=context(m,s,a)
    assert not c.dest(1022,m,s,a).exists()
    f=c.folder(1022,m,s,a,job);f.mkdir(exist_ok=False)
    engine=br.init(m,s,f,w)
    rows,xs,ids,prefixes,details=prep(q.r.CachedSize(engine.tok),docs,origin,m,s,a)
    print(m,a,details["coverage"],l.summarize(rows),len(ids),flush=True)
    bill=None
    if rows:
        bill=l.train(engine,rows)
        ap.core.save(engine,f/"adapter.safetensors")
    t1=time.monotonic();print("prepared",len(rows),round(t1-t0,1),flush=True)
    put(f/"generations.json",l.generate(engine,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(f,a not in REF),bill=bill,
          peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t0,prep_train_s=t1-t0),True)
def verify(job,m,s,a):
    docs,origin,w,sig=context(m,s,a)
    f=c.folder(1022,m,s,a,job)
    z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(f,a not in REF)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,xs,ids,prefixes,details=prep(tk,docs,origin,m,s,a)
    assert z["details"]==details and bool(rows)==(a not in REF)==bool(z["bill"])
    if rows:l.checkbill(z["bill"],rows)
    gens=read(f/"generations.json")
    scores,total=analyze(tk,xs,gens,prefixes)
    result=dict(model=m,seed=s,arm=a,details=details,scores=scores,totals=total,seconds=z["seconds"],
         peak=z["peak"],prep_train_s=z["prep_train_s"],inputs=sum(map(len,ids)),outputs=sum(map(len,gens)),
         cost=l.summarize(rows),padded=z["bill"]["padded"] if rows else 0)
    print(m,a,total,"overwrite",{k:sum(v["exact"][:444]) for k,v in scores.items()},flush=True)
    c.certify(f,c.dest(1022,m,s,a),result,job)
def pre(m,s="101701"):
    docs,f,proof=o.verified(m,s)
    tk=q.r.CachedSize(c.get_tokenizer(m));items,stats=accepted(tk,docs,f,m,s)
    data,basis=records(items,s)
    rows=prepare(tk,data);invariant(rows)
    for a in ALL:
        if a=="Observed":continue
        active,counts=assign(rows,data,s,a)
        assert l.summarize(active)["mass"]==len(data)
        assert len(active)==(len(data)+3)//4
    print(m,"passed",len(data),len(rows),Counter(x["role"] for x,t,v,z,ps in data),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
