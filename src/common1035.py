"""Match requests and exposures between two realized approval streams."""
import os,sys,time,sqlite3,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import transmit1025 as prev
import exchange1030 as lit
from exchange1030 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse,u,panel,grade
from transmit1025 import w10
DOC=ROOT/"notes/1035_pre.md"
ARMS=tuple(a+k+b for a,k,b in itertools.product("TI",("Log","Ind","Menu"),"TI"))

def context(m,s,a):
    assert a in ARMS
    targets={};adapters={};pins={}
    for t in ("T","I"):
        data,w,book,src=w10.context(m,s,t)
        d,files=w10.previous(1010,m,s,t,src,False)
        if t=="T":base=data;labels=book
        else:assert labels==book and base["wave2"]==data["wave2"]
        files.extend([w,d/"generations.json",DOC,Path(__file__),Path(prev.__file__),Path(lit.__file__),
                    Path(w10.__file__),Path(u.__file__),lit.DOC])
        for spec in (src["files"],c.pins(files)):
            for k,h in spec.items():assert pins.setdefault(k,h)==h
        targets[t]=d;adapters[t]=w
    assert adapters["T"]!=adapters["I"]
    return base,adapters[a[0]],labels,targets,dict(model=m,seed=s,arm=a,student=sha(adapters[a[0]]),files=pins)

def streams(tk,b,book,folders,m,s):
    ids,info=w10.encode(tk,b,book)
    xy={};stats={}
    for teacher,d in folders.items():
        assert read(d/"sealed.json")["details"]==info
        items,t=w10.select(tk,b,book,ids,read(d/"generations.json"),s)
        assert t==read(c.dest(1010,m,s,teacher)/"summary.json")["table"]
        xy[teacher]={x["key"]:(x,y,z) for x,y,z in items}
        assert len(items)==len(xy[teacher])
        stats[teacher]=dict(n=t["covered"],success=t["accepted"],table=hx(t),targets=t["targets"])
    keys=[k for k in xy["T"] if k in xy["I"]]
    assert keys==[k for k in xy["I"] if k in xy["T"]] and keys
    common=[];ys=[]
    for k in keys:
        x,y,z=xy["T"][k];x2,y2,z2=xy["I"][k]
        assert x==x2 and z==z2 and sum(y)>0 and sum(y2)>0
        common.append((x,y,z))
        ys.append([y,y2])
    steps,targets=r.encode(b,common,book,.5)
    rows=l.tokenize(tk,steps)
    assert sum(map(len,rows))==len(ys)*4 and len(rows)==(len(ys)+3)//4
    for step in rows:
        assert len(step)%4==0
        for k in range(0,len(step),4):
            S=step[k:k+4]
            assert S[0][2]==S[1][2] and S[2][2]==S[3][2]
            assert Counter(S[0][1]+S[3][1])==Counter(S[1][1]+S[2][1])
    return rows,np.array(ys,float).reshape(-1,2,2,2),dict(n=len(keys),common=hx(rows),targets=targets,
                  keys=hx(keys),responses=hx(ys),collect=stats)

def allocate(Y,a):
    c0="TI".index(a[-1]);mode=a[1:-1]
    assert a in ARMS and np.isin(Y,[0,1]).all() and (Y.sum((2,3))>0).all()
    P=Y/Y.sum((2,3),keepdims=True)
    p0=P[:,c0]
    other=P[:,1-c0] if mode=="Menu" else p0
    rows=p0.sum(2);cols=other.sum(1)
    gain=rows[:,:,None]*cols[:,None,:]
    w=p0 if mode=="Log" else gain
    assert np.all(w>=0) and np.allclose(w.sum((1,2)),1)
    assert np.allclose(w.sum(2),rows) and np.allclose(w.sum(1),cols)
    if mode=="Log":assert np.array_equal(w>0,Y[:,c0]>0)
    if mode=="Ind":assert np.allclose(w[:,0,0]*w[:,1,1],w[:,0,1]*w[:,1,0])
    assert not ((w>0)&(Y[:,c0].sum(2,keepdims=True)==0)).any()
    return w.reshape((-1,4)),Y[:,c0].reshape((-1,4))

def trainset(data,a):
    clean,Y,common=data
    W,approved=allocate(Y,a)
    steps=[]
    for j,step in enumerate(clean):
        steps.append([(key,ps,ys,float(W[4*j+k//4,k%4])) for k,(key,ps,ys,_) in enumerate(step)])
    assert abs(l.summarize(steps)["mass"]-common["n"])<1.e-5
    weighted={n:round(sum(len(row[k])*row[3] for step in steps for row in step),6)
              for k,n in ((1,"input"),(2,"output"))}
    inputs=list(W.sum(0))
    return steps,dict(**common,step_hash=hx(steps),mass=[float(x) for x in inputs],
             weighted=weighted,missed=round(float((W*(1-approved)).sum()),8),
             agreement=round(float((W[:,0]+W[:,3]).mean()),9),student=a[0],collector=a[-1])
def prep(tk,b,book,folders,m,s,a):
    data=streams(tk,b,book,folders,m,s)
    steps,j=trainset(data,a)
    ev,info=panel(tk,b)
    return steps,ev,info,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(1035,m,s,a).exists()
    folder=c.folder(1035,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,details=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),details["agreement"],flush=True)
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
    folder=c.folder(1035,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=prep(tk,b,book,source,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g=grade(tk,y,b,info)
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],grades=g,
             inputs=sum(sum(map(len,w0)) for w0 in ev.values()),outputs=sum(sum(map(len,w0)) for w0 in y.values()))
    print(a,{k:round(np.mean(v)*100,2) for k,v in g.items()},flush=True)
    c.certify(folder,c.dest(1035,m,s,a),result,job)


def pre(m,s="94301"):
    b,w,book,folders,sg=context(m,s,"TLogI")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    data=streams(tk,b,book,folders,m,s)
    log={}
    for a in ARMS:
        steps,d=trainset(data,a)
        log[a]=d
        if a.startswith("T"):print(m,a,d["n"],d["agreement"],d["missed"],d["weighted"],flush=True)
    for a in ARMS:
        assert log[a]["step_hash"]==log["T"+a[1:]]["step_hash"]
        if a[1:-1]=="Ind":
            assert log[a]["weighted"]==log["TLog"+a[-1]]["weighted"]
        if a[1:-1]=="Log":assert not log[a]["missed"]
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
