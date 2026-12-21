"""Refit after a model change with an explicit query interface. Never consult uncharged scores."""
import time,hashlib
import numpy as np
from joint_fit import Spec,fit
from joint_agent import MODES
from refit_cover import optimal
def hashed(coords,n=96):
    # Draw the same calibration keys regardless of fitted parameters.
    return np.array(sorted(range(len(coords)),key=lambda i:hashlib.sha256(('295|'+str(coords[i])).encode()).digest())[:n],int)
def transform(z,c):
    return np.clip(np.tanh((z-c[0])/c[1]),-1.+1.e-11,1.-1.e-11)
def ask(oracle,C,idx):
    d=np.asarray(oracle([C[k]for k in idx]),float)
    assert len(d)==len(idx)and np.isfinite(d).all()
    return d
def calibrate(oracle,C,n=96):
    keys=hashed(C,n)
    values=ask(oracle,C,keys)
    return keys,values,(float(values.mean()),max(.01,float(values.std())))
def radius(z):
    """Include a small allowance for round-off. The mathematical certificate is in exact arithmetic."""
    return (2.*(z.stats['totalgap']+1.e-9*max(1.,z.stats['n']*z.stats['prim'])))**.5
def missing(kernel,z,t,known):
    f=kernel.f
    i,j=f.pos,f.neg
    # The supplied t can use any placeholders. Replace them adversarially for this test.
    uncert=~(known[i]&known[j])
    worst=z.spec.r-z.d+np.where(known[j],z.b[j]*t[j],z.b[j])+np.where(known[i],-z.b[i]*t[i],z.b[i])
    frontier=worst+z.norm*radius(z)
    active=uncert&(frontier>=-1.e-9)
    idx=np.unique(np.r_[i[active],j[active]])
    return idx[~known[idx]],dict(interactions=int(sum(uncert)),hit=int(sum(active)),rad=radius(z),
       critical=int(sum(uncert&(worst>0))),peak=float(max(frontier[uncert],default=-1.)))
def solve(kernel,p,oracle,strategy='adverse',limit=5,ncal=96,tol=1.e-13,init=None):
    f=kernel.f
    start=time.monotonic()
    C=kernel.coords
    known=np.zeros(f.sz,bool);z=np.full(f.sz,np.nan)
    values=np.full(f.sz,np.nan);calidx,calvals,c=calibrate(oracle,C,ncal)
    known[calidx]=True;values[calidx]=calvals
    order=[calidx.tolist()]
    sign=np.ones(f.sz)
    sign[f.pos]=-1.
    stats=[];prev=None;elapsed=0.
    if init is not None:
        add=np.flatnonzero(~known&init.astype(bool))
        if len(add):
            order.append(add.tolist())
            values[add]=ask(oracle,C,add)
            known[add]=True
    for cnt in range(limit+2):
        z[known]=transform(values[known],c)
        t=np.where(known,z,sign if strategy=='adverse'else -sign if strategy=='optimistic'else 0.)
        keep=None
        if strategy=='reduced':keep=known[f.pos]&known[f.neg]
        ftime=time.monotonic()
        result=fit(f,kernel.A,kernel.features(p.gate),t,p,active=keep,start=prev,tol=tol)
        elapsed+=time.monotonic()-ftime
        idx,report=missing(kernel,result,t,known)
        if len(idx)>0 and cnt>=limit:idx=np.flatnonzero(~known)
        row=dict(batch=cnt,known=int(known.sum()),asked=len(idx),**report,elapsed=elapsed,steps=result.stats['steps'])
        stats.append(row)
        if len(idx)==0:break
        assert not known[idx].any()and len(set(idx))==len(idx)
        order.append(idx.tolist())
        values[idx]=ask(oracle,C,idx);known[idx]=True
        prev=result.state
    else:raise RuntimeError('termination failure')
    assert sum(map(len,order))==known.sum()
    assert len({i for seq in order for i in seq})==known.sum()
    # All terms still touching unknowns are inactive in the published optimizer and at the exact optimum.
    affected=~(known[f.pos]&known[f.neg])
    assert not (result.slope[affected]>0.).any()
    assert not (result.gradient[~known]!=0.).any()
    info=dict(strategy=strategy,n=f.sz,calibration=len(calidx),total=int(known.sum()),fraction=float(known.mean()),
         batches=len(order),fits=len(stats),ftime=elapsed,wall=time.monotonic()-start,iterations=sum(s['steps']for s in stats))
    return result,c,info,stats,order,values
def diagnostic(kernel,p,raw,options=('adverse',),ncal=96):
    from joint_fit import gather
    f=kernel.f;C=kernel.coords
    called=set()
    def oracle(keys):
        assert called.isdisjoint(keys)and len(set(keys))==len(keys)
        called.update(keys)
        return [raw[u][i]for u,i in keys]
    calidx,_,c=calibrate(oracle,C,ncal)
    t=transform(gather(C,raw),c)
    tic=time.monotonic()
    dense=fit(f,kernel.A,kernel.features(p.gate),t,p,tol=1.e-13)
    wall=time.monotonic()-tic
    must,opt=dense.certificate(f,t)
    i,j=f.pos,f.neg
    all_idx=set(calidx)
    costs={a:int(a not in all_idx)for a in range(f.sz)}
    r,v=dense.certificate(f,t,prices=costs)
    after=len(r|v|all_idx)
    for strategy in options:
        called.clear()
        sp,cent,info,stats,order,values=solve(kernel,p,oracle,strategy,ncal=ncal)
        assert c==cent
        error=abs(dense.stats['prim']-sp.stats['prim'])
        assert error<=max(dense.stats['totalgap'],sp.stats['totalgap'])/f.n+1.e-8
        diff=np.abs(dense.d-sp.d)
        # Norm of d_a involves no amplitude coordinates. The adverse bound is weaker and sufficient.
        assert np.max(diff-(radius(dense)+radius(sp))*dense.norm)<1.e-8
        assert np.max(abs(sp.h-(p.r-sp.d+sp.b[j]*t[j]-sp.b[i]*t[i]))[np.isfinite(values[i])&np.isfinite(values[j])],initial=0.)<1.e-8
        assert abs(dense.stats['replay']-sp.stats['replay'])<1.e-5
        assert sum(map(len,order))==info['total']==len(called)
        # Finite-tolerance certificates can differ near zero. Log the observed discrepancy rather than overclaim.
        chosen={a for sub in order for a in sub}
        assert all(known in chosen for known in r if known in all_idx)
        potential=p.r-dense.d+dense.b[i]+dense.b[j]>0.
        report=dict(**info,static=len(set(i[potential])|set(j[potential])),dense_time=wall,lower=len(must)+len(opt),
                  required=len(must),extra=len(opt),conditioned=after,over=info['total']-after,error=error,
                  gap=float(diff.max()),netdiff=float(np.max(abs(dense.gradient-sp.gradient))),
                  missed_required=len(must-chosen),threshold=radius(dense)+radius(sp))
        yield sp,dense,c,report,stats

