"""301. Exact small nonnegative circuits versus primal LPs for every revealed set.
The determinants below use small integers. No dependence on agent implementation.
"""
from itertools import combinations,product
from collections import Counter
import math,numpy as np
from scipy.optimize import linprog
def det(B):
    if len(B)==0:return 1
    if len(B)==1:return int(B[0][0])
    return sum((-1)**c*int(w)*det([r[:c]+r[c+1:] for r in B[1:]])for c,w in enumerate(B[0]))
def circuits(A):
    # rank k-1 and strict positive dependence, so supports are minimal.
    n,d=A.shape
    for k in range(1,min(n,d+1)+1):
        for R in combinations(range(n),k):
            M=A[list(R)]
            for I in combinations(range(d),k-1):
                T=M[:,list(I)].tolist()
                p=np.array([(-1)**c*det(T[:c]+T[c+1:])for c in range(k)],int)
                if np.all(p>0) or np.all(p<0):
                    if (p@M==0).all():
                        x=np.zeros(n,int);x[list(R)]=abs(p)//math.gcd(*p)
                        yield x
                    break
def feasible(A,z):
    if not len(A):return True,None
    prog=linprog(np.zeros(A.shape[1]),A_ub=-A,b_ub=-z,
       bounds=(None,None),method='highs',options={'threads':1})
    assert prog.status in (0,2),prog.message
    if prog.success:assert min(A@prog.x-z)>-1.e-6
    return prog.success,prog.x
def check(A,I,J,t,b,price,r,stats):
    # Neural outputs are b_i*t_i/10 and targets r. Multiply each constraint by 10.
    assert all(abs(t)<10)and np.all(b>0)
    d=10*r-b[I]*t[I]+b[J]*t[J]
    h=10*(r+b[I]+b[J])
    assert (d<h).all()
    B=list(circuits(A))
    assert all(np.all(p>=0)and p.sum()>0 and (p@A==0).all()for p in B)
    active=[p for p in B if p@d>0]
    rs=(r>=abs(b[I]-b[J])).all();high=(r>=b[I]+b[J]).all()
    if high:assert len(active)==len(B)
    stats['circuits']+=len(B);stats['positive']+=len(active)
    stats['high'if high else'equal_low'if len(set(b))==1 else'hetero_near'if rs else'hetero_far']+=1
    minima=np.full(5,price.sum()+1,int)
    for s in product([False,True],repeat=len(t)):
        q=np.array(s);inside=q[I]&q[J];u=~inside
        est=np.array([all(p[inside].any()for p in C)for C in (B,active)])
        # Test actual eligibility of each Q by three different primal LPs.
        va=10*r-b[I]*np.where(q[I],t[I],-10)+b[J]*np.where(q[J],t[J],10)
        trial=[]
        for v in (h,va,d):
            yes,w=feasible(A[u],v[u]);trial.append(yes)
            if yes and w is not None:
                a=np.maximum(d-A@w,0.)
                g=np.zeros(len(q))
                np.add.at(g,I,-a);np.add.at(g,J,a)
                assert max(abs(g[~q]),default=0.)<1.e-5
        assert est[0]==trial[0] and est[1]==trial[2]
        assert not trial[0]or trial[1]
        assert not trial[1]or trial[2]
        if rs:assert trial[1]==trial[0]
        if high:assert trial.count(trial[0])==3
        valid=np.r_[trial,est];minima[valid]=np.minimum(price@q,minima[valid])
        stats['masks']+=1
    full,audit,content,ht,ct=minima
    assert ht==full and ct==content and content<=audit<=full<=price.sum()
    if audit>content:stats['audit_above_training']+=1
    if audit<full:stats['audit_below_universal']+=1
    if content==0<audit:stats['empty_expensive']+=1
    return minima
def main():
    stats=Counter();rng=np.random.default_rng(301)
    small=np.zeros((1,1),int)
    idx=np.array([0]);jdx=np.array([1]);cost=np.array([2,3])
    t=np.array([9,-9])
    assert np.array_equal(check(small,idx,jdx,t,np.array([3,3]),cost,1,stats),[5,5,0,5,0])
    assert np.array_equal(check(small,idx,jdx,t,np.array([4,1]),cost,1,stats),[5,2,0,5,0])
    assert np.array_equal(check(small,idx,jdx,t,np.array([3,3]),cost,6,stats),[5]*5)
    for rep in range(112):
        n=int(rng.integers(2,8));k=int(rng.integers(1,n))
        es=list(product(range(k),range(k,n)))
        pick=rng.choice(len(es),min(len(es),int(rng.integers(1,9))),replace=False)
        i,j=np.array([es[z] for z in pick]).T
        A=rng.integers(-2,3,size=(len(i),int(rng.integers(1,4))))
        if rep%3==0:A[-1]=0
        if rep%3==1 and len(A)>1:A[0]=-A[-1]
        cost=rng.integers(1,12,n)
        b=rng.integers(1,8,n)
        if rep%4==0:b[:]=3;r=1
        if rep%4==1:r=int((b[i]+b[j]).max())
        if rep%4==2:r=int(max(1,abs(b[i]-b[j]).max()))
        if rep%4==3:r=1
        t=rng.integers(-9,10,n)
        if rep%5==0:t[:k]=9;t[k:]=-9
        check(A,i,j,t,b,cost,r,stats)
    print('verified',dict(stats),flush=True)
if __name__=='__main__':main()
