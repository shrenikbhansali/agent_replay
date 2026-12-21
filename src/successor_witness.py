"""297. Cheap program inconsistency and necessity of acquiring a model score on old successes."""
import time,sys,itertools
import numpy as np
from collections import defaultdict
from joint_agent import Meta,MODES
from budget_prep import setup,replay,OUT
from api_report import save
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

def pressure(A,caps):
    """p>=0, A' p=0, p<=caps. Numerical lower bounds depend on the linear solve."""
    res=linprog(-np.ones(len(A)),A_eq=csr_matrix(A.T),b_eq=np.zeros(A.shape[1]),
        bounds=np.column_stack((np.zeros(len(A)),caps)),method='highs',
        options={'time_limit':55,'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9,'threads':1})
    if not res.success:return dict(status=res.status,mass=-1.,resid=-1.,rows=-1,ratio=-1.)
    x=res.x
    return dict(status=0,mass=float(x.sum()),resid=float(np.abs(A.T@x).max()),rows=int(sum(x>1.e-9)),
              ratio=float(x.sum()/caps.sum()))

def exact(A,i,j):
    """Conflict packing, verified by exact cancellation of binary fp feature arrays."""
    total=np.zeros(2,int);taken=set()
    k=np.where((A==0).all(axis=1))[0]
    zero=set(i[k])|set(j[k])
    taken.update(zero)
    rows=defaultdict(list)
    for ix in np.flatnonzero((A!=0).any(axis=1)):
        y=A[ix].copy();y[y==0]=0.
        rows[y.tobytes()].append(ix)
    paired=found=0
    for x,group in rows.items():
        y=-np.frombuffer(x,A.dtype);y[y==0]=0.
        back=y.tobytes()
        if x>=back or back not in rows:continue
        count=0
        assert np.array_equal(A[group[0]],-A[rows[back][0]])
        found+=1
        for ix in group:
            if {i[ix],j[ix]}&taken:continue
            for other in rows[back]:
                if {i[other],j[other]}&taken:continue
                assert (A[ix]+A[other]==0.).all()
                taken.update({i[ix],j[ix],i[other],j[other]})
                paired+=1;count+=1;break
    return dict(zero_rows=len(k),zero_keys=len(zero),antipodes=found,packed=paired,bound=len(zero)+2*paired)

def compare(m,a,method):
    args=setup(m,a,method)
    v=replay(args)
    meta=Meta(v.bs,v.book,v.plans)
    data=[]
    for k,h in meta.channels.items():
        f=h.f
        fixed=dict(size=m,area=a,method=method,channel=k,archive=f.n,occurrences=f.sz,contrasts=len(h.A),dims=h.A.shape[1])
        stats=exact(h.A,f.pos,f.neg)
        print('analytic',fixed,stats,flush=True)
        lp=pressure(h.A,f.p.within()**.5/.3)
        print('LP',lp,flush=True)
        data.append(dict(**fixed,**stats,**lp))
    save(OUT/f'witness297_{m}_{a}_{method}.csv',data)

def proof():
    rng=np.random.default_rng(297)
    cases=sets=skipped=0
    for _ in range(96):
        n=int(rng.integers(2,8))
        k=int(rng.integers(1,n))
        es=list(itertools.product(range(k),range(k,n)))
        ix=rng.choice(len(es),min(len(es),int(rng.integers(1,9))),replace=False)
        i,j=np.array([es[u]for u in ix]).T
        A=rng.integers(-1,2,size=(len(i),int(rng.integers(1,4)))).astype(float)
        cost=rng.integers(1,8,n)
        z=rng.uniform(-.99,.99,n)
        fits={};found=[]
        for mask in range(1<<n):
            known=np.array([bool(mask>>r&1)for r in range(n)])
            gap=np.where(known[i],z[i],-1.)-np.where(known[j],z[j],1.)
            need=~(known[i]&known[j])
            if need.any():
                key=need.tobytes()
                if key not in fits:fits[key]=pressure(A[need],np.ones(sum(need)))['mass']<1.e-8
                yes=fits[key]
                for demand in (np.ones(len(i))*.8,.4-.2*gap):
                    solve=linprog(np.zeros(A.shape[1]),A_ub=-A[need],b_ub=-demand[need],
                            bounds=(None,None),method='highs',options={'threads':1})
                    assert solve.status in (0,2)and solve.success==yes
            else:yes=True
            sets+=1
            if yes:found.append((known.sum(),int(known@cost)))
        assert min(a for a,b in found)>=exact(A,i,j)['bound']
        if min(a for a,b in found)>0:skipped+=1
        cases+=1
    print('successor tests',cases,'partial calls',sets,'compulsory evidence cases',skipped)
if __name__=='__main__':
    if len(sys.argv)==1:proof()
    else:
        for m in sys.argv[1]:
            for a in sys.argv[2]:compare(m,a,sys.argv[3])

