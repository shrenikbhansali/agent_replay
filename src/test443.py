"""Finite reference checks for net service with every unresolved outcome pattern."""
from service443 import seek,rollout,excess,coefficients,reflected,fixed,score,Fraction,np
from itertools import product
from collections import Counter
from time import monotonic
def hist(n,f):
    h=Counter()
    for r in product((-1,1),repeat=n):
        R=np.r_[0,np.cumsum(r,dtype=int)]
        h[int(f(R))]+=1
    return h
def checkwalk():
    count=terms=0
    for n in range(13):
        h=hist(n,lambda R:R[-1]+R.max())
        def direct(d,x):return sum(t for y,t in h.items()if y>x),sum(max(y-x,0)*t for y,t in h.items())
        for x in range(-2*n-2,2*n+3):
            assert excess(n,x)==direct(n,x)
            terms+=1
        for a in (Fraction(1,20),Fraction(1,240),Fraction(1,3)):
            v=seek(n,direct,a)
            loss=min(x+Fraction(direct(n,x)[1],2**n)/a for x in range(-2*n-1,2*n+2))
            assert v[-1]==loss and rollout(n,a)==v[1]
        for k in range(n+1):
            h=hist(n,lambda R:R[-1]+R[k])
            for a in (Fraction(1,20),Fraction(1,240),Fraction(1,3)):
                assert fixed(n,k,a)==seek(n,direct,a)[1]
                count+=1
    print('reflection and calibration',terms,count,flush=True)
def check():
    # Each row is (incumbent succeeds, challenger succeeds).
    nworld=scenarios=checks=sharp=0
    for d in range(1,6):
        for m in (0,max(1,d//2),d):
            for den in (0,2):
                cost=np.zeros(d+1,int)if den==0 else np.arange(d+1)//den
                h=hist(d,lambda R:R[-1]+(R-cost)[:m+1].max())
                ref=np.repeat(list(h),list(h.values()))
                grid=np.arange(-2*d-1,2*d+2)
                better=np.maximum(ref[:,None]-grid,0).sum(0)
                for W in product(range(4),repeat=d):
                    # Fixed winners on each task. Generate all compatible uniform, independent marks.
                    r=(np.array(W)&1);a=(np.array(W)>>1)
                    keep=[tuple(([0]if not i else [])+([1]if not j else [])+[2])for i,j in zip(r,a)]
                    z=np.array(list(product(*keep)))
                    actual0=-((z==1)*r).sum(1)
                    actual=np.c_[actual0,actual0[:,None]+np.cumsum((z==2)*(a-r),1)]
                    estimate0=(z==0).sum(1)-(z==2).sum(1)
                    estimate=np.c_[estimate0,estimate0[:,None]+np.cumsum((z==0).astype(int)-(z==1),1)]
                    err=estimate-actual
                    assert (err.sum(0)<=0).all()
                    if 3 not in W:assert not err.sum(0).any()
                    val=(err-cost)[:,:m+1].max(1)
                    loss=np.maximum(val[:,None]-grid,0).sum(0)
                    assert np.all(loss*len(ref)<=better*len(z))
                    if all(x==2 for x in W):
                        assert np.array_equal(loss*len(ref),better*len(z))
                        sharp+=1
                    if den==0 and m==d:
                        assert int(np.sum(val>rollout(d)))*20<=len(val)
                        for k in (0,m):
                            q=score(z[0],np.where(z[0]==2,-1,0),np.arange(d),k,3 not in W)
                            assert q['total']==estimate[0,k]
                    checks+=len(grid);nworld+=1;scenarios+=len(val)
    print('conditional',nworld,scenarios,checks,sharp,flush=True)
def successes():
    # All disclosed active winners plus all unresolved configurations for every binary job pair.
    count=0
    for W in product(range(4),repeat=3):
        r=np.array(W)&1;a=np.array(W)>>1
        terms={}
        for j in product(range(3),repeat=3):
            z=np.array(j);y=np.where(z==2,-1,np.where(z==1,a,r))
            release=tuple(np.where(y==1,z,-1))
            rank=np.flatnonzero(y!=1)
            for k in range(len(rank)+1):
                out=score(z,y,rank,k,3 not in W)
                policy=np.where(z==2,0,z)
                for i in rank[:k]:
                    if z[i]==2:policy[i]=1
                gain=int((policy*(a-r)).sum())
                assert out['switches']==sum(z[rank[:k]]==2)
                key=release,k;terms[key]=terms.get(key,0)+out['total']-gain
                count+=1
        assert all(i<=0 for i in terms.values())
        if 3 not in W:assert not any(terms.values())
    print('including approvals',count,flush=True)
if __name__=='__main__':
    checkwalk();check();successes()
    for n in (100,500,1000,2800,3200):
        t=monotonic()
        q=seek(n,excess,Fraction(1,20))
        print('costs',n,q[0],q[1],fixed(n,0),fixed(n,n//4),fixed(n,n),round(monotonic()-t,3),flush=True)
