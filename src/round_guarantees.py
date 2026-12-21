"""Finite lower witnesses and uniform upper schedule. Notes 86, 87, 88."""
from fractions import Fraction as F
from math import isqrt
import math
import numpy as np
import switch_finite
from batches import prices,Request,Result,checked


def two_bound(n,W,alpha,lam,x):
    """Rational lower bound on D2/W. Inputs may be Fractions."""
    a,L,z=map(F,(alpha,lam,x))
    N=F(n,W)
    if not (0<L<1 and a>0 and 0<=z<=1):raise ValueError
    c=2*a+1
    if 4*N*L<c*(1-L):raise ValueError('convexity condition')
    f=L*(1-L)*z/(4*L+(1-L)*z)
    g=(a/c)**2/(c+N*z)-F(1,4*n)
    return N*max(0,min(f,g))


def sequential_bound(n,W,M,q):
    """Rational lower bound D_seq/W for every sequential protocol, note 88."""
    p=F(M,n);q=F(q)
    if not 0<p<1 or not 0<q<F(1,3):raise ValueError
    return F(M*M,M*M+M+1)*(1-p)*(1-3*q)/(1+(1-p)*(1-2*q)*W*p/(q*(1-q)))


def examples():
    import stats_io as io
    data=[]
    for n,w in [(200,1),(500,2),(2000,1),(29375,13),(50000,2),(350000,2),(1000000,1),(20000000,1),(1000000000,20)]:
        N=F(n,w)
        alpha=max(1,round(.5*float(N)**.25))
        lam=F(1,math.ceil(2*float(N)**.25)+1)
        x=F(1,isqrt(n//w))
        if (n,w)==(50000,2):alpha=6;lam=F(1,28);x=F(1,171)
        val=two_bound(n,w,alpha,lam,x)
        m=max(2,round(float(N)**(1/3)));q=F(1,2*m)
        lower=sequential_bound(n,w,m,q)
        row=dict(n=n,W=w,alpha=alpha,lam=str(lam),x=str(x),two=str(val),two_lower=float(val),
                 M=m,q=str(q),sequential=str(lower),seq_lower=float(lower),four_upper=16.)
        if (n,w)==(50000,2):
            cert=io.csv_rows(io.RES/'rounds/cert1/certificate.csv')
            bound=max(F(int(r['upper']),int(r['denominator'])) for r in cert)
            assert bound<F(143,100) and val>33 and lower>F(85,100)
            row.update(four_upper=float(bound),certificate=str(bound),gap=float(val/bound),sequential_ratio=float(bound/lower))
        print(row)
        data.append(row)
    io.write('rounds/witnesses.csv',data)
    for row in io.csv_rows(io.RES/'rounds/game.csv'):
        if int(row['b'])!=2:continue
        n,w=int(row['n']),int(row['W'])
        compare=float(row['upper'])/w
        for lam in [F(1,2),F(1,3),F(2,3)]:
            for a in [F(1,2),F(1),F(2)]:
                if 4*F(n,w)*lam<(2*a+1)*(1-lam):continue
                for j in range(11):
                    assert float(two_bound(n,w,a,lam,F(j,10)))<=compare+1.e-9
        for i in range(1,n):
            for q in [F(1,10),F(1,5)]:
                assert float(sequential_bound(n,w,i,q))<=compare+1.e-9
    print('checked against all available finite two-round brackets')


def length(n,W,H):
    """Guarded four-wave rule, not the asymptotic or 50k certificate rule."""
    minimum=isqrt(n//W)//2;maximum=n//(6*W)
    assert 2<=minimum<=maximum
    return 3*W*np.minimum(maximum,np.maximum(minimum,4*(np.asarray(H)+1)))


def reservation(W,L,c):
    return W*np.minimum(np.asarray(L)//(3*W),np.asarray(c)+1)


def requests(n,old_cost,rng):
    """Same API as switch_finite.requests. Guarantee D4/W<=16 for n>=2W."""
    w=prices(old_cost);W=sum(w)
    if n<16*W:return (yield from switch_finite.requests(n,w,rng))
    order=rng.permutation(n)
    p=n//2;empty=np.empty(0,int)
    y,_=yield Request(order[:p].copy(),empty,'pilot')
    first=checked(y,(p,))
    H=int(first.sum())
    L=int(length(n,W,H))
    rounds=1
    if n-L>p:
        z,_=yield Request(order[p:n-L].copy(),empty,'extend')
        first=np.r_[first,checked(z,(n-p-L,))]
        rounds+=1
    c=int(first.sum())
    h=int(reservation(W,L,c))
    y,_=yield Request(order[n-L:n-h].copy(),empty,'screen')
    rounds+=1
    pos=np.flatnonzero(np.r_[first,checked(y,(L-h,))])
    C=len(pos);j=min(C,h//W)
    v=np.zeros(len(w))
    if C:
        q=rng.choice(pos,j,False) if C>j else pos
        _,x=yield Request(empty,order[q].copy(),'verify')
        ok=~checked(x,(len(w),j))
        v=(C/j)*(ok*np.where(q<n-L,1.,L/(L-h))).sum(axis=1)
        rounds+=1
    ans=Result(n,v,n-h,j,W,rounds,'guard',dict(H=H,c=c,C=C,L=L,h=h))
    assert ans.cost<=n and rounds<=4 and n-h>=p
    return ans


def audit(n,ask_y,predecessors,rng,old_cost):
    old=tuple(predecessors)
    if len(old)!=len(old_cost):raise ValueError
    gen=requests(n,old_cost,rng)
    try:
        req=next(gen)
        while True:
            if len(req.current):response=ask_y(req.current.copy()),None
            else:response=None,[fn(req.previous.copy()) for fn in old]
            req=gen.send(response)
    except StopIteration as stop:
        if not isinstance(stop.value,Result):raise RuntimeError
        return stop.value


if __name__=='__main__':examples()
