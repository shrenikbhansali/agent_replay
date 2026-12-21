"""Solve the adaptive, universal LP for finite observable tags, including unobserved tag assignments."""
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,vstack
from lesson_flow import topology,margins,flat,pl

@lru_cache(None)
def states(n,q):
    assert n>=2 and 1<=q<=3 and (q+1)**n<=20000
    U=np.arange((q+1)**n)
    base=(q+1)**np.arange(n)
    digit=(U[:,None]//base)%(q+1)
    seen=digit>0
    mask=seen@(1<<np.arange(n))
    depth=seen.sum(1)
    u,a=np.where(~seen)
    e=np.arange(len(u))
    t=u[:,None]+(1+np.arange(q))[None,:]*base[a,None]
    src=coo_matrix((np.ones(len(u)),(u,e)),shape=(len(U),len(u))).tocsr()
    dst=coo_matrix((np.ones(t.size),(t.ravel(),np.repeat(e,q))),shape=src.shape).tocsr()
    return U,base,digit,seen,mask,depth,u,a,t,src,dst

def design(y,q=2):
    y=np.asarray(y,int)
    n=y.shape[1]
    assert np.all(y>=0)and np.all(y<q)
    memb=topology(n)[2]
    radix=states(n,q)[1]
    return ((y+1)*radix)@memb.T

def solve(price,reference,q,features=None):
    n=reference.shape[1]
    U,base,digit,seen,mask,depth,u,a,t,src,dst=states(n,q)
    assert price.shape==(len(U),n)
    ref=reference[mask]
    m=margins(reference)
    src_ok=depth<n
    A=[src[src_ok],dst[1:]]
    b=[m[mask[src_ok]],m[mask[1:]]]
    if features is not None:
        for x in np.asarray(features).reshape(-1,n):
            assert len(x)==n and np.max(abs(x))>0
            x=x/np.max(abs(x))
            A.append(src.multiply(x[a]).tocsr()[src_ok])
            b.append((ref@x)[src_ok])
    A=vstack(A,format='csr')
    b=np.concatenate(b)
    assert np.max(abs(A@ref[u,a]-b))<1e-8
    objective=price[u,a]
    answer=linprog(-objective*1000,A_eq=A,b_eq=b,method='highs',
       options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    assert answer.success,answer.message
    assert np.max(abs(A@answer.x-b))<1e-8
    f=np.zeros_like(price,float)
    f[u,a]=np.maximum(answer.x,0.)
    assert abs((f*price).sum()+answer.fun/1000)<1e-7
    return f

def evaluate_flow(f,signals):
    return f[design(signals,2)]
def check_flow(f,ref,q=2,features=None):
    n=ref.shape[1]
    U,base,digit,seen,mask,depth,u,a,t,src,dst=states(n,q)
    assert f.min()>=-1.e-10 and not f[seen].any()
    worlds=(np.arange(q**n)[:,None]//q**np.arange(n))%q
    # Enumerate all tag worlds and apply only causal local probabilities. Compare with
    # the reference from scratch, including all hypothetical first-hit events.
    rows=design(worlds,q)
    g=f[rows]
    m=margins(ref)
    s,t=topology(n)[0:2]
    E=np.zeros((len(worlds),1<<n));E[:,0]=1.
    ctr=0.
    for z in range((1<<n)-1):
        w=g[:,z]
        probs=w/w.sum(1,keepdims=True)
        next_=s[z]|t
        good=(next_!=z)
        E[:,next_[good]]+=E[:,z,None]*probs[:,good]
        ctr=max(ctr,float(np.max(abs(w.sum(1)-m[z]))))
    survival=(s[:,None]&s[None,:])==0
    v=0.
    for k in range(n+1):
        ok=topology(n)[3]==k
        v=max(v,float(np.max(abs((E-m)[:,ok]@survival[ok]))))
    if features is not None:
        for cost in np.asarray(features).reshape(-1,n):
            delta=(g-ref[None,:,:])@cost
            ctr=max(ctr,float(np.max(abs(delta@survival))))
    assert max(v,ctr)<1e-7,(v,ctr)
    return v,ctr

def edge_price(hit,mark,value,q):
    n=hit.shape[1]
    U,base,digit,seen,mask,depth,u,a,t,src,dst=states(n,q)
    rows=design(mark,q)
    assert hit.shape==mark.shape
    r=topology(n)
    pos,a=r[4:6]
    is_live=(hit@r[1])[:,None]&pos[None,:]==0
    val=np.broadcast_to(value,(len(hit),1<<n,n))[:,pos,a]
    weights=is_live*val/len(hit)
    out=np.zeros((len(U),n))
    np.add.at(out,(rows[:,pos],a[None,:]),weights)
    return out
def cue():
    from lesson_flow import order_flow,rotations
    ref=order_flow([(0,)+t for t in rotations((1,2,3))]+[(0,)+t for t in rotations((1,3,2))])
    mark=np.array([[0,0,0,0],[1,0,0,0]])
    hit=np.array([[0,1,0,0],[0,1,0,0]])
    value=np.eye(4)[[2,3],None,:]
    out=[]
    for q,d in [(1,mark*0),(2,mark)]:
        c=edge_price(hit,d,value,q)
        plus=solve(c,ref,q)
        minus=solve(-c,ref,q)
        # The mandatory opening creates structurally unreachable rows, so check them by margins.
        for x in (plus,minus):
            sub=x[design(d,q)]
            for y in sub:assert np.max(abs(margins(y)-margins(ref)))<1.e-8
        out.append([float(np.sum(plus*c)),float(np.sum(minus*c))])
    assert np.allclose(out,[[.5,.5],[2/3,1/3]])
    return out
if __name__=='__main__':print('cue',cue())

