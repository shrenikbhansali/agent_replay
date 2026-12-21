"""Compile service-matched search orders in O(n log n) time.

Polar edge rearrangement follows Bader & Finkelshtein (2020) and the rank-two
Kemeny reduction of Close and Sort (arXiv 2611.10538). Here the means are removed
by common mean ranks and both traversals are separately randomized policies.
"""
import numpy as np

def softmax(z):
    u=np.exp(z-np.max(z,axis=-1,keepdims=True))
    return u/u.sum(-1,keepdims=True)

def polar(p,q):
    """Inputs broadcast over the last axis. p is the current goal, q a future utility."""
    x=np.asarray(q,float)
    y=np.asarray(p,float)
    x,y=np.broadcast_arrays(x-x.mean(-1,keepdims=True),y-y.mean(-1,keepdims=True))
    pi=np.argsort(np.arctan2(y,x),axis=-1,kind='stable')
    u=np.take_along_axis(x,pi,-1);v=np.take_along_axis(y,pi,-1)
    d=(np.cumsum(u,-1)*v-np.cumsum(v,-1)*u).sum(-1)
    return pi,d

def traverse(pi,start,direction):
    assert direction in (-1,1)
    pos=(np.asarray(start)[...,None]+direction*np.arange(pi.shape[-1]))%pi.shape[-1]
    return np.take_along_axis(pi,np.broadcast_to(pos,pi.shape),axis=-1)

def pos(pi):return np.argsort(pi,axis=-1)
def probability(pi,i,j):
    """i present request location, j future location. Integrate over starts."""
    n=pi.shape[-1]
    rank=pos(pi)
    ig=np.take_along_axis(rank,np.asarray(i)[...,None],-1)[...,0]
    ih=np.take_along_axis(rank,np.asarray(j)[...,None],-1)[...,0]
    return 1.-((ig-ih)%n)/n

def expected(p,q,pi):
    """Independent target positions. Utility can be a signed vector."""
    a=np.take_along_axis(p,pi,-1)
    b=np.take_along_axis(q,pi,-1)
    return np.sum(np.cumsum(b,axis=-1)*a,axis=-1)

def empirical_cycle(pi,now,future):
    """Arbitrary sets of hits. Explicit per-start simulation for small test cases."""
    left=[];right=[]
    for d,out in [(1,left),(-1,right)]:
        for i in range(pi.shape[-1]):
            order=traverse(pi,i,d)
            g=np.take_along_axis(now,order,-1)
            h=np.take_along_axis(future,order,-1)
            assert g.any(-1).all() and h.any(-1).all()
            a=np.argmax(g,-1)
            b=np.argmax(h,-1)
            out.append((a+1,(b<=a)*1.))
    A,B=map(lambda x:np.stack([np.stack(t)for t in x]),(left,right))
    assert np.array_equal(np.sort(A[:,0],axis=0),np.sort(B[:,0],axis=0))
    return A.mean(0),B.mean(0)

