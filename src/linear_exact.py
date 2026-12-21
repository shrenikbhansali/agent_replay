"""Rational checks for the two 120 constructions. All comparisons exact.
No random integration. Includes singular submatrices and loss matrices.
"""
from fractions import Fraction
from itertools import combinations
from time import monotonic
from pathlib import Path
import sympy as sp
import csv,sys,random
from math import comb
from stats_io import write

def coeff(M,k):
    if k<0 or k>M.rows:return 0
    return (-1)**k*M.charpoly().all_coeffs()[k]

def problem(n,d,variant,seed):
    r=n-d
    rng=random.Random(seed)
    def rand(a,b):
        return sp.Matrix(a,b,lambda i,j:rng.randrange(-2,3))
    Q=sp.eye(n)
    for u in range((0,1,4)[variant]):
        v=rand(n,1)
        if (v.T*v)[0]:Q=Q*(sp.eye(n)-2*v*v.T/(v.T*v)[0])
    assert Q.T*Q==sp.eye(n)
    U=Q[:,:d]
    V=Q[:,d:]
    A=rand(r,r)
    T=A.T*A+sp.eye(r) if variant else sp.eye(r)
    T=T/T.trace()
    B=rand(d,d)
    L=B*B.T+sp.eye(d)if variant!=1 else sp.ones(d,d)
    Z=rand(d,r)
    return U,V,T,L,Z

def verify(n,d,s,variant,seed):
    start=monotonic();r=n-d;q=n-s;h=s-d
    U,V,T,L,Z=problem(n,d,variant,seed)
    D=U*U.T+V*T*V.T
    H=V*T.inv()*V.T
    f=coeff(T,h);g=coeff(T.inv(),q)
    assert f==g*T.det()
    assert f>0 and g>0
    rhs=coeff(T,h+1)/f
    bound=sp.Rational(q,r*(h+1))
    assert rhs==coeff(T.inv(),q-1)/g and 0<=rhs<=bound
    mass=0;mean=sp.zeros(d,n)
    second=sp.zeros(d,d)
    charged=sp.zeros(d,d)
    oldcharge=sp.zeros(d,d)
    risk=sp.zeros(r,r)
    shiftcost=0;zero=0;near=0
    for j in combinations(range(n),q):
        a=[i for i in range(n)if i not in j]
        E=sp.eye(n)[a,:]
        X=E*U
        W=D[a,a]
        G=X.T*W.inv()*X
        prior=G.det()*W.det()
        oldcharge+=W.det()*G.adjugate()
        F=U[list(j),:]
        R=V[list(j),:]
        M=R*T.inv()*R.T
        assert M==H[list(j),list(j)]
        w=M.det()
        assert prior*g==w*f and w>=0
        if q:charged+=F.T*M.adjugate()*F
        if not w:
            zero+=1
            near+=int(M.rank()==q-1)
            assert G.rank()<d
            continue
        p=w/g;mass+=p
        A=G.inv()*X.T*W.inv()*E
        if q:
            B=-F.T*M.inv()*R*T.inv()
            C=Z-(F.T+Z*R.T)*M.inv()*R*T.inv()
            assert C*R.T==-F.T
            delta=Z*L.trace()
            null=delta-delta*R.T*M.inv()*R*T.inv()
            assert null*R.T==sp.zeros(d,q) and (C-Z)*T*null.T==sp.zeros(d,d)
        else:
            B=sp.zeros(d,r);C=Z
        assert A==U.T+B*V.T and A*U==sp.eye(d)
        assert A[:,list(j)]==sp.zeros(d,q)
        assert B*T*B.T==G.inv()-sp.eye(d)
        mean+=p*A
        second+=p*B*T*B.T
        risk+=p*B.T*L*B
        shiftcost+=p*((L*(C-Z)*T*(C-Z).T).trace()-(L*Z*T*Z.T).trace())
    assert mass==1 and mean==U.T
    assert oldcharge==f*(rhs+1)*sp.eye(d)
    assert charged==g*rhs*sp.eye(d)
    slack=sp.eye(d)*rhs-second
    if not zero:assert slack==sp.zeros(d,d)
    for k in range(1,d+1):
        for subset in combinations(range(d),k):assert slack[list(subset),list(subset)].det()>=0
    m=(T*risk).trace()
    assert 0<=m==(L*second).trace()<=L.trace()*bound and shiftcost<=m
    return dict(n=n,d=d,s=s,h=h,q=q,variant=variant,seed=seed,sets=comb(n,s),
            zero=zero,corank_one=near,trace_L=L.trace(),unit_bound=str(bound),
            unit_prior=str(rhs),risk=str(m),shift=str(shiftcost),
            slack=str(slack.trace()),seconds=round(monotonic()-start,4))

def main(variant):
    records=[]
    grid=[(n,d,s)for n in range(2,7)for d in range(1,n)for s in range(d,n+1)]
    grid.extend([(7,2,4),(7,3,4),(7,4,6),(7,6,6),(8,3,5),(8,1,4),(8,4,4),(8,6,7)])
    for n,d,s in grid:
        r=verify(n,d,s,variant,120000+n*1000+d*100+s*10+variant)
        records.append(r)
        print(n,d,s,r['sets'],r['zero'],r['seconds'],flush=True)
    print('cases',len(records),'sets',sum(x['sets']for x in records),'singular',sum(x['zero']for x in records))
    write(f'linear/exact{variant}.csv',records)
if __name__=='__main__':main(int(sys.argv[1]))
