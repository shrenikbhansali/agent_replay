"""Exact value curves for fixed rankings under uniform k-of-t availability.

All features must be constructed for the full slate. The resulting scores are
frozen before availability is sampled. For a centered linear single-judge fit
no unavailable score is needed because row constants do not change the order.
"""
import numpy as np
from rank2.mt_eval import rank_matrix,choose
from rank2.route import center,scale,expectation,features,ridge

def weights(scores,ks):
    """Return [item, system, rule, width] selection probabilities. Exact score ties."""
    n,t,j=scores.shape
    assert np.isfinite(scores).all() and min(ks)>=1 and max(ks)<=t
    order=np.argsort(-scores,axis=1,kind='stable')
    y=np.take_along_axis(scores,order,axis=1)
    starts=np.ones_like(y,dtype=bool)
    starts[:,1:]=y[:,1:]!=y[:,:-1]
    index=np.arange(t)[None,:,None]
    lo=np.maximum.accumulate(index*starts,axis=1)
    ends=np.ones_like(starts)
    ends[:,:-1]=starts[:,1:]
    hi=np.minimum.accumulate(np.where(ends,index+1,t)[:,::-1],axis=1)[:,::-1]
    inverse=np.empty_like(order)
    np.put_along_axis(inverse,order,index,axis=1)
    first,last=[np.take_along_axis(x,inverse,axis=1) for x in (lo,hi)]
    # Direct lookup for singleton ranks preserves the small probabilities near
    # the bottom. Sum tied consecutive masses by a reverse cumulative sum.
    a=rank_matrix(t)[np.array(ks,dtype=int)-1]
    r=np.column_stack([np.cumsum(a[:,::-1],axis=1)[:,::-1],np.zeros(len(ks))]).T
    p=(r[first]-r[last])/(last-first)[...,None]
    assert np.allclose(p.sum(1),1.,rtol=0,atol=2.e-12) and p.min()>=0
    return p

def components(p,y,w,domains):
    n,t,m,k=p.shape
    assert y.shape==(n,t) and w.shape==(n,) and np.all(w>0) and np.isclose(w.sum(),1)
    assert domains.shape==(n,)
    share=np.einsum('n,ntmk->mkt',w,p)
    item=np.einsum('nt,ntmk->nmk',y,p)
    grade=np.einsum('n,nmk->mk',w,item)
    mix=share@(w@y)
    conditional=np.zeros_like(grade)
    for d in np.unique(domains):
        idx=np.where(domains==d,w,0.)
        conditional+=np.einsum('n,ntmk,t->mk',idx,p,idx@y/idx.sum())
    assert np.max(np.abs(grade-mix-np.einsum('n,ntmk,nt->mk',w,p,y-w@y)))<2.e-10
    return item,share,dict(grade=grade,mix=mix,signal=grade-mix,within=grade-conditional,
                       between=conditional-mix,concentration=np.square(share).sum(2))

def historical(mu,d):
    # Break grade ties by system index. Stable order after selecting the anchor.
    t=len(mu)
    b=int(choose(mu))
    order=np.argsort(-mu,kind='stable')
    first=np.r_[b,order[order!=b]]
    return np.broadcast_to(-np.argsort(first,kind='stable').astype(float),(d,t))

def offsets(x,z,y,w):
    """Mean grade plus an increasing, within-system linear correction.

    Residualize historical grades and scores on system and item indicators.
    All model grades are in [0,1]. The output order equals the single raw
    judge's order with a constant offset per system when beta is positive.
    """
    assert y.shape==x.shape and x.shape[1]==z.shape[1]
    xc=center(x)
    base=w@xc
    h=xc-base
    yc=center(y)
    dev=yc-w@yc
    den=w@np.square(h).mean(1)
    num=w@(h*dev).mean(1)
    beta=max(0.,num/den) if den>1.e-24 else 0.
    correction=w@y-beta*(w@x)
    return correction+beta*z,float(beta)

def primary(A,Y,B,w,choices,extra=True):
    n,t,j=A.shape
    assert (t,j)==B.shape[1:] and Y.shape==(n,t) and np.isfinite(Y).all()
    assert Y.min()>=0 and Y.max()<=1 and abs(w.sum()-1)<1.e-10
    mu=w@Y;b=int(choose(mu))
    out={'History':historical(mu,len(B)),'Random':np.zeros(B.shape[:2])}
    for name,num in choices.items():
        out[name]=B[:,:,num]
    betas=[]
    for a in range(j):
        g,beta=offsets(A[:,:,a],B[:,:,a],Y,w)
        out['Raw'+str(a)]=B[:,:,a]
        out['Offset'+str(a)]=g
        betas.append(beta)
    for name in choices:out[name+'Offset']=out['Offset'+str(choices[name])]
    if not extra:return out,betas
    f=features(A,B,w)
    for name,x,z in [('Borda',f['p'].mean(2),f['q'].mean(2)),('Zmean',f['x'].mean(2),f['z'].mean(2))]:
        out[name]=z
        out[name+'Offset']=offsets(x,z,Y,w)[0]
    out['Zmedian']=np.median(f['z'],axis=2)
    # Compare offset to fixed-grid shrinkage of per-query scores to their
    # own historical means. Nothing here sees assessment outcomes.
    for name in ('Pair','Full'):
        a=choices[name]
        for l in (0.,.125,.25,.5):
            out[name+'Shrink'+str(l)]=l*B[:,:,a]+(1-l)*(w@A[:,:,a])
    x=np.concatenate([center(f['X']),center(f['r'])],2)
    z=np.concatenate([center(f['Z']),center(f['s'])],2)
    x0=expectation(w,x)
    beta=ridge(x-x0,center(Y)-w@center(Y),w,.01)
    out['Rich']=mu+(z-x0)@beta
    # Bonus for priority, avoiding a k-dependent switch. At the complete
    # slate a tie at the bonus threshold splits the winners.
    out['Bonus']=out['Rich']+.10*np.eye(t)[b]
    out['NoID']=center(f['Z'])@ridge(center(f['X']),center(Y),w,.01)
    return out,betas
