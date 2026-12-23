"""Change only which successful pairs trade their histories in the positional task."""
import os,sys,time,sqlite3
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import order1060 as parent
from order1060 import rail,route,c,l,ap,br,q,ROOT,sha,read,put,hx,CAP,parse
DOC=ROOT/"notes/1062_pre.md"
LVLS=("N1","N2","N4","N8","N16","Eighth","Quarter","Half","Three","Balance","Carry","Other","Random")
SOFT=("Low","High","Within","Split")
REPS=("","B","C")
ARMS=tuple(a+k for a in LVLS+SOFT for k in (REPS if a not in ("Within","Low","High") else ("",)))
def split(a):
    assert a in ARMS
    if a in LVLS+SOFT:return a,""
    assert a[:-1] in LVLS+SOFT and a[-1] in REPS
    return a[:-1],a[-1]
def context(m,s,a):
    split(a)
    task,src,sig=parent.context(m,s,"T")
    return task,src,dict(sig,arm=a,files={**sig["files"],**c.pins([Path(__file__),DOC])})
def eligible(tk,task,mats):
    before={x["key"]:x["before"] for x in task["practice"]}
    result={}
    for k,offers,y,success in mats:
        if y!=[1,0,0,1]:continue
        kept=[]
        for cur,prior,resp in success:
            assert cur==prior
            _,args=route.decode(parse(l.answer(tk,resp,cap=CAP)),cur)
            kept.append(any(before[k].get(n) and before[k][n]==args.get(n) for n in route.ENDS))
        assert len(kept)==2
        result[k]=sum(kept)
    return result
def plan(mats,kept,s,a):
    level,salt=split(a)
    order=sorted(kept,key=lambda k:hx(["1062",s,k,salt]))
    n=len(order)
    carry=[k for k in order if kept[k]==2];other=[k for k in order if kept[k]!=2]
    budget=min(len(carry),len(other),n//2)
    mass=sum(sum(y) for _,_,y,_ in mats)
    initial=sum(y[1]+y[2] for _,_,y,_ in mats)
    balanced=min(range(n+1),key=lambda i:abs(mass-2*(initial+i*2)))
    nums={"Eighth":n//8,"Quarter":n//4,"Half":n//2,"Three":3*n//4,"Balance":balanced}
    if level in ("Carry","Other","Random"):
        keys={"Carry":carry,"Other":other,"Random":order}[level][:budget]
    elif level.startswith("N"):keys=order[:int(level[1:])]
    elif level in nums:keys=order[:nums[level]]
    else:keys=order
    portions={k:8 for k in keys}
    if level in SOFT:
        for i,k in enumerate(order):
            portions[k]={"Low":1,"High":7,"Within":4,"Split":7 if i<n//2 else 1}[level]
    return portions,dict(eligible=n,half=n//2,retained=[len(carry),len(other),sum(v==1 for v in kept.values())],
        budget=budget,start=initial,rank=hx(order),selected=hx(sorted(portions.items())),
        n=len(portions),sum8=sum(portions.values()),carry=sum(k in portions for k in carry))
def allocation(mats,kept,s,a):
    portions,stats=plan(mats,kept,s,a)
    baseline,base=parent.allocation(mats,s,"T")
    steps=[];credit=[];weighted=[0,0];cross=0;hist=Counter()
    for j,(key,offers,y,answers) in enumerate(mats):
        if j%4==0:steps.append([])
        t=portions.get(key,0)
        if t:assert y==[1,0,0,1] and len(answers)==2
        prev_counts=[0,0]
        for cur,prev,resp in answers:
            pair=[8-t,t] if prev==0 else [t,8-t]
            assert sum(pair)==8
            credit.append(pair)
            for r,u in enumerate(pair):
                inp=offers[2*cur+r]
                steps[-1].append((key,inp,resp,u/8))
                weighted[0]+=len(inp)*u;weighted[1]+=len(resp)*u
                hist[str(F(u,8))]+=1
                cross+=u*(cur!=r);prev_counts[r]+=u
        assert prev_counts==[8*(y[0]+y[2]),8*(y[1]+y[3])]
    assert [str(F(v,8)) for v in weighted]==base["weighted"]
    assert cross==8*stats["start"]+2*stats["sum8"]
    assert len(steps)==len(baseline)
    for actual,orig in zip(steps,baseline,strict=True):
        assert [z[:3] for z in actual]==[z[:3] for z in orig]
        delta=Counter()
        for (_,p0,y0,w0),(_,p1,y1,w1) in zip(actual,orig,strict=True):
            if w0!=w1:
                assert (w0-w1)*8==int((w0-w1)*8)
                for token,count in Counter(p0).items():delta[token]+=count*int((w0-w1)*8)
        assert not any(delta.values())
    bill=l.summarize(steps)
    if split(a)[0] not in SOFT:assert bill==l.summarize(baseline) and dict(hist)==base["hist"]
    return steps,dict(weighted=base["weighted"],hist=dict(hist),changed=2*stats["n"],credits=hx(credit),
                      plan=stats,cross=cross/(8*bill["mass"]),reference=hx(baseline))
def prep(tk,task,src,m,s,a):
    mats,ids,info=parent.base(tk,task,src,m,s)
    rows,performance=allocation(mats,eligible(tk,task,mats),s,a)
    return rows,ids,dict(**info,**performance)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    task,src,sig=context(m,s,a)
    assert not c.dest(1062,m,s,a).exists()
    folder=c.folder(1062,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,src/"adapter.safetensors")
    rows,ids,meta=prep(q.r.CachedSize(engine.tok),task,src,m,s,a)
    print(m,a,l.summarize(rows),meta["changed"],meta["cross"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,1),flush=True)
    gens={}
    for k,t in ids.items():
        gens[k]=l.generate(engine,t,cap=CAP)
        print(m,a,k,len(t),round(time.monotonic()-t0,1),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,design=meta,bill=bill,hashes=rail.assets(folder,"Matched"),
               seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    task,src,sig=context(m,s,a)
    folder=c.folder(1062,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["job"]==job and z["hashes"]==rail.assets(folder,"Matched") and z["sig"]==sig
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,meta=prep(tk,task,src,m,s,a)
    assert z["design"]==meta
    l.checkbill(z["bill"],rows)
    raw=read(folder/"generations.json")
    assert raw.keys()==ids.keys() and all(len(t)==len(ids[k]) for k,t in raw.items())
    table=rail.grade(tk,task,raw)
    print(m,s,a,rail.summary(table),flush=True)
    c.certify(folder,c.dest(1062,m,s,a),dict(model=m,seed=s,arm=a,details=meta,panels=table,train=z["train"],
              seconds=z["seconds"],peak=z["peak"],cost=l.summarize(rows),padded=z["bill"]["padded"]),job)

def pre(m,s="99101"):
    task,src,sig=context(m,s,"Half")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    mats,ids,info=parent.base(tk,task,src,m,s)
    kept=eligible(tk,task,mats)
    print(m,s,"eligible",len(kept),dict(Counter(kept.values())),flush=True)
    for a in LVLS+SOFT+("HalfB","HalfC"):
        rows,details=allocation(mats,kept,s,a)
        print(m,s,a,details["plan"]["n"],details["plan"]["carry"],details["cross"],flush=True)
    print(m,s,"passed",len(mats),info["approved"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

