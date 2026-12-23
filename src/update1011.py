"""Two successive policy updates and a support-matched switch on the first update."""
import os,sys,time,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import again1010 as w10
from again1010 import f,u,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse
D1=ROOT/"notes/1011_pre.md"
D2=ROOT/"notes/1012_pre.md"
SWITCH=("Switch","Half","Spread")
def study(a):
    if a in SWITCH:return 1012
    assert len(a)==2 and a[0] in "TIU" and a[1] in "TIU"
    return 1011

def context(m,s,a):
    d0=study(a)
    if d0==1012:
        b,w,book,d,src=u.context(m,s,"T")
        files=[D2]
    else:
        b,w,book,src=w10.context(m,s,a[0])
        d,files=w10.previous(1010,m,s,a[0],src,False)
        files.extend([d/"generations.json",D1])
    return b,w,book,d,dict(model=m,seed=s,arm=a,files={**src["files"],**c.pins([Path(__file__),Path(w10.__file__),*files])})

def verified_set(tk,b,book,d,m,s,a):
    if study(a)==1012:return u.verified_set(tk,b,book,d,m,s,"Four")
    ids,details=w10.encode(tk,b,book)
    assert details==read(d/"sealed.json")["details"]
    items,stats=w10.select(tk,b,book,ids,read(d/"generations.json"),s)
    assert stats==read(c.dest(1010,m,s,a[0])/"summary.json")["table"]
    return items,stats

def eligible(items,s):
    return sorted([i for i,(_,y,_) in enumerate(items) if y==[1,0,0,1]],
              key=lambda i:hx(["1012",str(s),items[i][0]["key"]]))

def weights(items,a,s):
    if study(a)==1011:return u.specific(items,"Four",a[1]),None
    chosen=eligible(items,s)
    take=chosen[:len(chosen)//2] if a=="Half" else chosen
    assert len(chosen)>0
    z=u.specific(items,"Four","T")
    for i in take:z[i]=np.array([0.,1.,1.,0.]) if a!="Spread" else np.full(4,.5)
    return z,dict(eligible=len(chosen),swapped=len(take),keys=hx([items[i][0]["key"] for i in take]))

def check_switch(rows,items,a,s):
    assert a in SWITCH and len(items)==sum(map(len,rows))//4
    w,sw=weights(items,a,s)
    material=[z for step in rows for z in step]
    count=np.zeros(4);moved=failed=0.
    for i,(x,y,t) in enumerate(items):
        cells=material[i*4:i*4+4]
        assert [k for k,_,_,_ in cells]==[x["key"]+f"_{j//2}{j%2}" for j in range(4)]
        assert cells[0][2]==cells[1][2] and cells[2][2]==cells[3][2]
        assert Counter(cells[0][1]+cells[3][1])==Counter(cells[1][1]+cells[2][1])
        a0=np.array([z[3] for z in cells])
        assert np.array_equal(w[i],a0)
        if a!="Spread":assert sorted(a0)==sorted(y)
        for j in (0,1):
            assert np.array_equal(a0.reshape(2,2).sum(j),np.array(y).reshape(2,2).sum(j))
        if not np.array_equal(a0,y):assert y==[1,0,0,1] and a0[1]==a0[2]>0
        for k in (1,2):
            assert sum(len(z[k])*val for z,val in zip(cells,a0))==sum(len(z[k])*val for z,val in zip(cells,y))
        moved+=np.abs(a0-y).sum()/2.
        failed+=np.dot(a0,1-np.array(y))
        count+=a0
    assert failed==moved==sw["swapped"]*(1 if a=="Spread" else 2)
    return dict(mass=count.tolist(),support_shift=float(moved),failed=float(failed),
                diagonal=float(count[0]+count[3]),switch=sw)

def trainset(tk,b,book,items,stats,a,s):
    assert stats["mode"]=="Four" and len(items)==stats["covered"]
    steps,targets=r.encode(b,items,book,.5)
    z,_=weights(items,a,s)
    rows=l.tokenize(tk,u.arrange(steps,z))
    if a in SWITCH:
        view=check_switch(rows,items,a,s)
        assert stats["patterns"]["1001"]==view["switch"]["eligible"]
    else:
        view=u.validate(rows,items,"Four",a[1])
        if a[1]=="I":
            assert abs(view["diagonal"]-stats["diagonal_i"])<1e-5
            assert abs(view["failed"]-stats["failed_credit"])<1e-5
        if a[1]=="T":assert view["support_shift"]==0
    weights0={n:sum(len(row[k])*row[3] for step in rows for row in step) for k,n in ((1,"input"),(2,"output"))}
    common=hx([[(k,x,y) for k,x,y,w in step] for step in rows])
    assert abs(l.summarize(rows)["mass"]-stats["accepted"])<1.e-5
    return rows,dict(collect=stats,targets=targets,common=common,step_hash=hx(rows),assignment=view,weighted=weights0)

def prep(tk,b,book,folder,m,s,a):
    items,stats=verified_set(tk,b,book,folder,m,s,a)
    rows,j=trainset(tk,b,book,items,stats,a,s)
    raw,info,shows=r.render(b)
    ev={k:l.inputs(tk,ps) for k,ps in raw.items()}
    assert max(len(z) for group in ev.values() for z in group)+CAP<=4096
    return rows,ev,info,shows,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(study(a),m,s,a).exists()
    folder=c.folder(study(a),m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,shows,details=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),details["assignment"],flush=True)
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
    folder=c.folder(study(a),m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,shows,details=prep(tk,b,book,source,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g={"legacy":l.grade(tk,y["legacy"],b["dev_eval"],views="DL",cap=CAP),
       "current":r.score(tk,y["current"],b,info,shows)}
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"])
    for key,views in (("legacy","DL"),("current",r.VIEWS)):
        result[key]=dict(grades={name:t0.tolist() for name,t0 in g[key].items()},views=views,
                 levels=l.report(g[key],b["dev_eval"],views=views),inputs=sum(map(len,ev[key])),outputs=sum(map(len,y[key])))
    result["current"]["info"]=info
    print(a,result["legacy"]["levels"]["all"]["strict"],result["current"]["levels"]["all"]["exact"],flush=True)
    c.certify(folder,c.dest(study(a),m,s,a),result,job)

def pre(m,s="94301"):
    b,w,book,d,sig=context(m,s,"Switch")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,stats0=verified_set(tk,b,book,d,m,s,"Switch")
    rows,details=u.trainset(tk,b,book,items,stats0,"T")
    yes=l.summarize(rows)
    for a in SWITCH:
        z,_=weights(items,a,s)
        X=u.arrange(rows,z)
        v0=check_switch(X,items,a,s)
        costs=l.summarize(X)
        assert all(costs[k]==v for k,v in yes.items() if a!="Spread" or k!="nonzero")
        print(a,"eligible",v0["switch"]["eligible"],"moved",v0["support_shift"],flush=True)
    test=[(x,[int(z) for z in format(i%15+1,"04b")],x["call"]) for i,x in enumerate(b["wave2"])]
    # Tokenization and distinct-render checks only. This synthetic census never enters a fit.
    steps,_=r.encode(b,test,book,.5);rows=l.tokenize(tk,steps)
    for a in ("TT","TI","IT","II"):
        z,_=weights(test,a,s);u.validate(u.arrange(rows,z),test,"Four",a[1])
    print(m,"passed",len(items),len(test),flush=True)
def late(m,s,a):
    b,w,book,d,sig=context(m,s,a)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items,stats0=verified_set(tk,b,book,d,m,s,a)
    rows,k=trainset(tk,b,book,items,stats0,a,s)
    print(m,a,"late passed",len(items),l.summarize(rows),k["assignment"],flush=True)
if __name__=="__main__":{"pre":pre,"late":late,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
