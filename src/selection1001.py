"""Matched updates conditional on actual successes in the historical two-registry deployment."""
import os,sys,time,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import filter1000 as f
from filter1000 import r,h,q,p,c,v,br,ap,l,read,put,ROOT,hx,sha,CAP,parse,dump
DOC=ROOT/"notes/1001_pre.md"
METHODS=("T","I","U","Aligned","Cross","Menu")
def split(a):
    if a in METHODS:return "Four",a
    for k in ("One","New","Past"):
        if a.startswith(k) and a[len(k):] in METHODS and a[len(k):]!="I":return k,a[len(k):]
    raise ValueError(a)
def context(m,s,a):
    split(a)
    b,w,book,folder,proof,src=f.verified(m,s)
    files=[Path(__file__),DOC,Path(f.__file__),f.DOC,w,*proof]
    return b,w,book,folder,dict(src,arm=a,files={**src["files"],**c.pins(files)})
def verified_set(tk,b,book,folder,m,s,mode):
    ids,choices,details=f.encode(tk,b,book,s)
    assert details==read(folder/"sealed.json")["details"]
    proposals=read(folder/"generations.json")
    # Ensure selection has no access to responses, inputs or grades for any non-assigned view.
    if mode!="Four":
        active={4*i+j for i,selected in enumerate(choices[mode]) for j in selected}
        proposals=[y if i in active else None for i,y in enumerate(proposals)]
        ids=[y if i in active else None for i,y in enumerate(ids)]
        assert len(active)==733
    items,stats=f.select(tk,b,book,ids,choices,proposals,s,mode)
    observed=read(c.dest(1000,m,s,"Grid")/"summary.json")
    assert stats==observed["tables"][mode] and observed["details"]==details
    return items,stats

def alloc(y,mode,policy):
    y=np.asarray(y,dtype=float).reshape(2,2)
    assert np.isin(y,[0,1]).all()
    n=y.sum()
    assert n>0 and (mode=="Four" or n==1)
    row=y.sum(1);col=y.sum(0)
    if policy=="T":w=y
    elif policy=="I":w=np.outer(row,col)/n
    elif policy=="U":w=np.full((2,2),n/4)
    elif policy=="Menu":w=np.repeat(row[:,None],2,axis=1)/2
    elif policy in ("Cross","Aligned"):
        totals=np.full(2,n/2) if mode=="Four" else row
        w=np.diag(totals)
        if policy=="Cross":w=np.fliplr(w)
    else:raise ValueError(policy)
    if policy in ("T","I","Menu") or (mode!="Four" and policy!="U"):assert np.allclose(w.sum(1),row)
    if policy in ("T","I"):assert np.allclose(w.sum(0),col)
    assert w.min()>=0. and abs(n-w.sum())<1e-9
    return w.ravel()

def specific(items,mode,policy):
    return [alloc(y,mode,policy) for x,y,t in items]
def arrange(steps,weights):
    out=[]
    for j,step in enumerate(steps):
        new=[]
        for k,(key,x,y,_) in enumerate(step):
            new.append((key,x,y,float(weights[4*j+k//4][k%4])))
        out.append(new)
    assert sum(len(g) for g in out)==4*len(weights)
    return out
def validate(rows,items,mode,policy):
    tally=np.zeros(4);moved=0.;failed=0.;total=0
    for i,step in enumerate(rows):
        assert len(step)%4==0
        for offset in range(0,len(step),4):
            x,y,label=items[4*i+offset//4]
            cells=step[offset:offset+4]
            assert [k for k,_,_,_ in cells]==[x["key"]+f"_{j//2}{j%2}" for j in range(4)]
            assert cells[0][2]==cells[1][2] and cells[2][2]==cells[3][2]
            # This identity and equal individual margins imply equal weighted input histograms.
            assert Counter(cells[0][1]+cells[3][1])==Counter(cells[1][1]+cells[2][1])
            w=np.array([row[3] for row in cells])
            assert np.allclose(alloc(y,mode,policy),w)
            tally+=w;total+=sum(y)
            moved+=np.abs(w-y).sum()/2
            failed+=sum(w[k] for k in range(4) if y[k]==0)
            if policy=="I":
                for k in (1,2):
                    num=sum(len(z[k])*mass for z,mass in zip(cells,w))
                    truth=sum(len(z[k])*mass for z,mass in zip(cells,y))
                    assert abs(num-truth)<1e-7
    assert abs(total-tally.sum())<1e-5
    return dict(mass=tally.tolist(),support_shift=float(moved),failed=float(failed),diagonal=float(tally[0]+tally[3]))

def trainset(tk,b,book,items,stats,a):
    mode,policy=split(a)
    assert stats["mode"]==mode and len(items)==stats["covered"]
    steps,targets=r.encode(b,items,book,.5)
    rows=l.tokenize(tk,arrange(steps,specific(items,mode,policy)))
    view=validate(rows,items,mode,policy)
    if policy=="I":
        assert abs(view["diagonal"]-stats["diagonal_i"])<1e-5
        assert abs(view["failed"]-stats["failed_credit"])<1e-5
    if policy=="T":assert view["failed"]==view["support_shift"]==0.
    weights={n:sum(len(row[k])*row[3] for step in rows for row in step) for k,n in ((1,"input"),(2,"output"))}
    common=hx([[(k,x,y) for k,x,y,w in step] for step in rows])
    return rows,dict(collect=stats,targets=targets,common=common,step_hash=hx(rows),assignment=view,weighted=weights)

def prep(tk,b,book,folder,m,s,a):
    items,stats=verified_set(tk,b,book,folder,m,s,split(a)[0])
    rows,j=trainset(tk,b,book,items,stats,a)
    raw,info,shows=r.render(b)
    ev={k:l.inputs(tk,ps) for k,ps in raw.items()}
    assert max(len(z) for group in ev.values() for z in group)+CAP<=4096
    return rows,ev,info,shows,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(1001,m,s,a).exists()
    folder=c.folder(1001,m,s,a,job);folder.mkdir(exist_ok=False)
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
    folder=c.folder(1001,m,s,a,job)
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
    c.certify(folder,c.dest(1001,m,s,a),result,job)

def pre(m,s="94301"):
    b,d,w,book,sig=f.context(m,s,"Grid")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    items=[(x,[int(z) for z in format(i%15+1,"04b")],x["call"]) for i,x in enumerate(b["wave1"])]
    assert len(items)==733
    st,targets=r.encode(b,items,book,.5)
    base=l.tokenize(tk,st)
    for policy in METHODS:
        rows=arrange(base,specific(items,"Four",policy))
        print(m,policy,validate(rows,items,"Four",policy),flush=True)
    for mode in ("One","New","Past"):
        short=[(x,[int(j in f.chosen(x,s,mode)) for j in range(4)],target) for x,y,target in items[:20]]
        for policy in METHODS:
            rows=arrange(base[:5],specific(short,mode,policy))
            validate(rows,short,mode,policy)
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
