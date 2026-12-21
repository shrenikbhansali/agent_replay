"""Exact tree pricing for the unrestricted lower (93) and numerical 73 test."""
import itertools
from functools import lru_cache
from fractions import Fraction as F
import math
import sys
import stats_io as io
import dense
import numpy as np


def lower(n,W,M):
    p=F(M,n)
    q=W*p*(1-p)/(1+W*p*(1-p))
    if not 0<p<1 or W*p>1-p*q:raise ValueError((p,q))
    bound=(1-p)*(1-q)**2*M**2/(M**2+M*(1-p)+1)
    return p,q,bound


def witness():
    records=[]
    def add(n,W,M):
        p,q,val=lower(n,W,M)
        row=dict(n=n,W=W,M=M,p=str(p),q=str(q),lower=str(val),seq_lower=float(val))
        if (n,W)==(50000,2):
            assert M==100 and val==F(97460937500000,99429743693313)
            cert=io.csv_rows(io.RES/'insertion/verified.csv')[-1]
            assert cert['rule']=='91'
            upper=F(cert['main'])
            assert upper/val<F(1021,1000)
            row.update(upper=str(upper),factor=str(upper/val),ratio=float(upper/val),root=math.sqrt(upper/val))
        records.append(row)
        print(row)
    for d in io.csv_rows(io.RES/'rounds/witnesses.csv'):
        n=int(d['n']);W=int(d['W'])
        M=max(1,round(math.sqrt(n/(1+2*W))))
        add(n,W,M)
    io.write('insertion/lower.csv',records)
    for z in io.csv_rows(io.RES/'rounds/game.csv'):
        n=int(z['n']);W=int(z['W'])
        ub=float(z['upper'])/W
        for M in range(1,n):
            try:b=lower(n,W,M)[-1]
            except ValueError:continue
            assert float(b)<ub+1.e-10


def rational(prices,p):
    """Exact DP over all ternary observation states, including null sets."""
    W=sum(prices);costs=(1,*prices)
    q=W*p*(1-p)/(1+W*p*(1-p));beta=p*(1-p)*(1-q)**2
    assert W*p<=1-p*q and q*(1-q)==W*beta
    lam=[F(w,W) for w in prices]
    mass={};Y={}
    for x in itertools.product(range(2),repeat=len(costs)):
        y=x[0];b=sum(x[1:])
        mass[x]=(1-p)*(b==0) if not y else p*q**b*(1-q)**(len(prices)-b)
        Y[x]=[int(y and not t) for t in x[1:]]
    assert sum(mass.values())==1

    @lru_cache(None)
    def dp(state):
        free=[i for i,v in enumerate(state) if v<0]
        if not free:
            return mass[state],tuple(mass[state]*t for t in Y[state]),F(0),()
        children=[]
        costs_here=[]
        for j in free:
            a,b=[dp(state[:j]+(k,)+state[j+1:]) for k in (0,1)]
            weight=a[0]+b[0]
            means=tuple(v+w for v,w in zip(a[1],b[1]))
            children.append((weight,means))
            costs_here.append(a[2]+b[2]+weight*beta*costs[j])
        assert len(set(children))==1
        leaf=sum(w*v*(weight-v)/weight for w,v in zip(lam,means)) if weight else F(0)
        return weight,means,min(leaf,*costs_here),tuple(costs_here)
    prob,means,value,starts=dp((-1,)*len(costs))
    assert prob==1 and all(r==p*(1-q) for r in means)
    assert value==starts[0]==beta*(1+W*p)
    assert min(starts[1:])>=value and dp.cache_info().currsize==3**len(costs)
    return dict(w=str(prices),p=str(p),q=str(q),risk=str(value),price=str(beta),
                excess_first_x=str(min(starts[1:])-value),states=dp.cache_info().currsize)


def energy(prices,e,gamma):
    """Dual of 73, using weighted sum of conditional moments at each leaf."""
    W=sum(prices);k=len(prices)
    a,z,u,limit=dense.saddle(W,e,gamma,True)
    old=(min(1-u,e)-e*(1-u))/(1-e)
    lam=np.asarray(prices)/W
    d=k+1
    ids=np.arange(2**d)
    labels=((ids[:,None]>>np.arange(d))&1)
    y=labels[:,0:1]
    px=np.where(y,1-u,old)
    mass=np.where(y,e,1-e)[:,0]*np.where(labels[:,1:],px,1-px).prod(axis=1)
    assert mass.min()>0 and abs(mass.sum()-1)<1.e-12
    T=y*(1-labels[:,1:])
    V=u*(y-e)/a+(T-u*y)/z
    beta=e*(1-e)*(u/a)**2
    assert abs((mass@V)).max()<1.e-11
    costs=(1,*prices)
    @lru_cache(None)
    def opt(mask,ones):
        use=(ids&mask)==ones
        prob=mass[use].sum()
        leaf=lam@((mass[use]@V[use])**2)/(prob*beta)
        trial=[]
        for j,c in enumerate(costs):
            if (1<<j)&mask:continue
            off=opt(mask|(1<<j),ones)[0]
            on=opt(mask|(1<<j),ones|(1<<j))[0]
            trial.append(off+on-c*prob)
        return max([leaf,*trial]),trial
    top,starts=opt(0,0)
    value=2*lam@(mass@(T*V))-e*u*(1-e*u)-gamma*beta
    assert abs(top)<5.e-9 and abs(starts[0])<5.e-9 and abs(value-limit)<5.e-10,(prices,e,gamma,top,starts,value,limit)
    assert opt.cache_info().currsize==3**d
    return dict(w=str(prices),W=W,e=e,gamma=gamma,a=a,z=z,u=u,value=limit,computed=value,
          discrepancy=abs(value-limit),start_y=starts[0],start_x=max(starts[1:]),surplus=top,states=opt.cache_info().currsize)


def verify():
    vectors=[(1,),(2,),(7,),(13,),(1,1),(1,2),(1,7),(2,3),(5,8),(7,13),(1,1,5),(1,2,4),
             (1,2,3,4),(3,1,2,7),(1,1,1,1,2),(1,2,3,4,7,13)]
    exact=[];real=[]
    for w in vectors:
        W=sum(w)
        for p in [F(1,500),F(1,50*W),F(1,2*W),F(3,5*W)]:
            exact.append(rational(w,p))
        for e in (.0001,.001,.01,.05,.1,.2,.3,.4,.49,.5):
            for g in (.05,.25,.5,.95,1.):
                real.append(energy(w,e,g))
        print(w,len(exact),len(real),flush=True)
    io.write('insertion/local_trees.csv',exact)
    io.write('insertion/energy.csv',real)
    print('exact',sum(r['states'] for r in exact),'numeric',sum(r['states'] for r in real),
          max(r['surplus'] for r in real),max(r['discrepancy'] for r in real))


if __name__=='__main__':witness();verify()
