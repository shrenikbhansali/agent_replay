"""Within-step linear controls for pairing and frozen-teacher difficulty."""
from pathlib import Path
import os,sys,time,sqlite3,itertools
import numpy as np
import loss1033 as r0
import exchange1030 as test
from loss1033 import sw,u,f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse
DOC=ROOT/"notes/1034_pre.md"
PAIRS=(("MoreConflict","MoreMatch"),("Hard","Easy"),("AllConflict","AllMatch"),("GlobalConflict","GlobalMatch"))
ARMS=sum(PAIRS,())
SIG=np.asarray([1.,-1.,-1.,1.])

def solve(value,resource,cap):
    """Maximize value dot x for resource dot x=0, |x_i|<=cap_i."""
    value,resource,cap=map(lambda z:np.asarray(z,float),(value,resource,cap))
    assert value.shape==resource.shape==cap.shape and value.ndim==1 and np.all(cap>=0)
    x=cap*np.sign(value)
    ix=np.flatnonzero((resource!=0)&(cap>0))
    lam=0.
    if len(ix):
        ratio=value[ix]/resource[ix]
        mass=np.abs(resource[ix])*cap[ix]
        order=np.argsort(-ratio,kind="stable")
        spent=0.;half=mass.sum()*.5
        lam=ratio[order[np.searchsorted(np.cumsum(mass[order]),half)]]
        for i in order:
            increment=max(0.,min(mass[i],half-spent))
            k=ix[i]
            x[k]=np.sign(resource[k])*cap[k]*(2*increment/mass[i]-1)
            spent+=increment
        assert np.isclose(spent,half,atol=1e-10)
    dual=np.abs(value-lam*resource)@cap
    # A zero objective can leave arbitrary movements among exact ties. Suppress those steps.
    if dual<1e-10:x[:]=0.
    assert np.all(np.abs(x)<=cap+1.e-10)
    assert abs(x@resource)<1.e-7 and np.isclose(x@value,dual,atol=1.e-7,rtol=1.e-8)
    return x

def shifts(y,h,a):
    assert a in ARMS
    eligible=(y[:,0]==y[:,3])&(y[:,1]==y[:,2])
    cap=.9*y.sum(1)/4*eligible
    flag=np.zeros_like(h);ones=np.ones_like(h)
    for start in range(0,len(y),4):
        sl=slice(start,start+4)
        if a in PAIRS[0]:flag[sl]=solve(ones[sl],h[sl],cap[sl])
        elif a in PAIRS[1]:flag[sl]=solve(h[sl],ones[sl],cap[sl])
        elif a in PAIRS[2]:flag[sl]=cap[sl]
    if a in PAIRS[3]:flag=solve(ones,h,cap)
    if a in ("MoreConflict","Easy","AllConflict","GlobalConflict"):flag=-flag
    return flag,eligible

def allocate(items,loss,a):
    y=np.asarray([v0 for x,v0,t0 in items],float)
    center=np.asarray(u.specific(items,"Four","I"))
    assert y.shape==loss.shape==center.shape and (y.sum(1)>0).all()
    h=loss@SIG;d,eligible=shifts(y,h,a)
    out=center+d[:,None]*SIG
    opposite=center-d[:,None]*SIG
    assert np.all(out>=0) and np.all(opposite>=0)
    assert np.array_equal(out>0,center>0) and np.allclose(np.sort(out,axis=1),np.sort(opposite,axis=1))
    assert all(np.allclose(out.reshape(-1,2,2).sum(ax),y.reshape(-1,2,2).sum(ax)) for ax in [1,2])
    assert np.all(out[~eligible]==center[~eligible])
    mean_loss=[];delta=[];shift=[];moving=[]
    for i in range(0,len(out),4):
        b=slice(i,i+4)
        n=y[b].sum()
        mean_loss.append(float((loss[b]*out[b]).sum()/n))
        delta.append(float(d[b]@h[b]/n))
        shift.append(float(2*d[b].sum()/n))
        moving.append(int((np.abs(d[b])>1e-8).sum()))
        assert abs(delta[-1]-mean_loss[-1]+(loss[b]*center[b]).sum()/n)<1.e-8
    if a in PAIRS[0]:assert max(map(abs,delta))<1.e-8
    if a in PAIRS[1]:assert max(map(abs,shift))<1.e-8
    if a in PAIRS[3]:assert abs(d@h)<1.e-7
    analysis=dict(eligible=int(eligible.sum()),moving=sum(moving),steps=len(moving),
        active_steps=sum(v0>0 for v0 in moving),loss=float(np.mean(mean_loss)),loss_delta=float(np.mean(delta)),
        raw_loss=float((loss*out).sum()/y.sum()),max_step_loss_delta=max(map(abs,delta)),
        agreement=float(out[:,[0,3]].sum()/y.sum()),share_delta=float(2*d.sum()/y.sum()),
        expected_share=float(np.mean(shift)),max_step_share_delta=max(map(abs,shift)),
        weight_change=float(2*np.abs(d).sum()/y.sum()),coeff=d.tolist(),init=mean_loss)
    return out,analysis

def context(m,s,a):
    assert a in ARMS
    b,w,book,d,sig=r0.context(m,s)
    folder,proof=sw.w10.previous(1033,m,s,"NLL",sig,False)
    src=read(c.dest(1033,m,s,"NLL")/"summary.json")
    files=[Path(__file__),DOC,Path(r0.__file__),Path(test.__file__),test.DOC,*proof,folder/"generations.json"]
    return b,w,book,d,src,dict(sig,arm=a,files={**sig["files"],**c.pins(files)})

def trainset(rows,items,data,src,a):
    assert data==src["details"]
    new,exposure=allocate(items,np.asarray(src["loss"],float),a)
    weighted=u.arrange(rows,new)
    per={field:sum(len(row[k])*row[3] for step in weighted for row in step) for k,field in ((1,"input"),(2,"output"))}
    assert all(np.isclose(data["weighted"][k],per[k],rtol=1.e-10) for k in per)
    assert l.summarize(weighted)["nonzero"]==data["collect"]["support_i"]
    return weighted,dict(collect=data["collect"],common=data["common"],targets=data["targets"],step_hash=hx(weighted),
                         exposure=exposure,weighted=per)
def prep(tk,b,book,d,src,m,s,a):
    base,items,meta=r0.design(tk,b,book,d,m,s)
    rows,j=trainset(base,items,meta,src,a)
    ev,info=test.panel(tk,b)
    return rows,ev,info,dict(**j,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,src,sig=context(m,s,a)
    assert not c.dest(1034,m,s,a).exists()
    folder=c.folder(1034,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,details=prep(q.r.CachedSize(engine.tok),b,book,source,src,m,s,a)
    print(m,a,l.summarize(rows),details["exposure"]["moving"],flush=True)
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
    b,w,book,source,src,sig=context(m,s,a)
    folder=c.folder(1034,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=prep(tk,b,book,source,src,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g=test.grade(tk,y,b,info)
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],grades=g,
             inputs=sum(sum(map(len,w0)) for w0 in ev.values()),outputs=sum(sum(map(len,w0)) for w0 in y.values()))
    print(a,{k:round(np.mean(v)*100,2) for k,v in g.items()},flush=True)
    c.certify(folder,c.dest(1034,m,s,a),result,job)

def pre(m,s="94301"):
    b,w,book,d,src,sig=context(m,s,"MoreConflict")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    base,items,meta=r0.design(tk,b,book,d,m,s)
    for a in ARMS:
        rows,data=trainset(base,items,meta,src,a)
        print(m,a,{k:round(v0,7) for k,v0 in data["exposure"].items() if k not in ("coeff","init")},flush=True)
    print(m,"passed",flush=True)
def unit():
    rng=np.random.default_rng(10342026)
    for n in range(1,7):
        for i in range(300):
            value=rng.normal(size=n);ub=rng.uniform(size=n);res=rng.normal(size=n)
            if i%2==0:res[i%n]=0.
            if i%3==0:ub[(i+1)%n]=0.
            if i%5==0:value=res
            ans=solve(value,res,ub)
            opts=[0.]
            for j in range(n):
                for q0 in itertools.product((-1,1),repeat=n-1):
                    ids=[h for h in range(n) if h!=j];vec=np.zeros(n)
                    vec[ids]=ub[ids]*q0
                    if res[j]==0:
                        if abs(res@vec)>1.e-9:continue
                        vec[j]=ub[j]*np.sign(value[j])
                    else:vec[j]=-(res@vec)/res[j]
                    if abs(vec[j])<=ub[j]+1.e-9:opts.append(vec@value)
            assert abs(ans@value-max(opts))<1.e-7
    print("passed 1800 independent enumeration checks",flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre,"unit":unit}[sys.argv[1]](*sys.argv[2:])
