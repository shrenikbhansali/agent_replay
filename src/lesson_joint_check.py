"""Enumerate order laws, independently of the dynamic program or prior flow solver."""
import json,numpy as np
from itertools import permutations
from scipy.optimize import linprog
from lesson_joint import general_cycle,centered,sum_order,weight,capacity_witness,fallback
from lesson_cycle import polar
from skill_nouns import DST

def run(n):
    rng=np.random.default_rng(24400+n)
    orders=np.array(list(permutations(range(n))))
    m=len(orders)
    ranks=np.argsort(orders,axis=1)
    prior=ranks[:,:,None]>=ranks[:,None,:]
    subsets=np.arange(1<<n)
    survival=((np.cumsum(1<<orders,1)[:,None,:]&subsets[None,:,None])==0).reshape(m,-1).T.astype(float)
    unit=(ranks[:,:,None]==np.arange(n)).reshape(m,-1).T.astype(float)
    any_pair=np.block([[np.ones((1,m)),np.zeros((1,m))],[np.zeros((1,m)),np.ones((1,m))],[survival,-survival]])
    any_rhs=np.r_[1.,1.,np.zeros(len(survival))]
    fixed_pair=np.vstack((any_pair,np.c_[unit,np.zeros_like(unit)]))
    fixed_rhs=np.r_[any_rhs,np.full(len(unit),1./n)]
    def solve(v,fixed=False,means=False):
        E,b=(fixed_pair,fixed_rhs)if fixed else(any_pair,any_rhs)
        if means:
            E=np.vstack((any_pair[:2],np.c_[ranks.T,-ranks.T]))
            b=np.r_[1.,1.,np.zeros(n)]
        ans=linprog(-np.r_[v,-v],A_eq=E,b_eq=b,method='highs')
        assert ans.success
        return -ans.fun
    def single(v):
        ans=linprog(-v,A_eq=unit,b_eq=np.full(len(unit),1/n),method='highs')
        assert ans.success
        return -ans.fun
    errors=[]
    def check(*x):errors.append(float(np.max(x)-np.min(x)));assert errors[-1]<1e-8,(n,x)
    for k in range(13):
        if k<=4:M=rng.dirichlet(np.full(n*n,.2)).reshape(n,n)
        elif k<=8:M=rng.normal(size=(n,n))
        elif k==9:M=np.tile(rng.normal(size=n),(n,1))
        else:
            a=rng.uniform(size=n);b=rng.normal(size=n)
            M=np.outer(a/a.sum(),b)
        v=(prior*M).sum((1,2))
        pi,gap=general_cycle(M)
        w=centered(M)
        K=np.array([sum_order(w,arr)for arr in orders])
        check(gap,max(K),-min(K),weight(M,pi)-weight(M,pi[::-1]),solve(v),solve(v,means=True))
        check(weight(M,pi),single(v))
        if k>=10:check(gap,float(polar(a/a.sum(),b)[1]))
        if k==9:check(gap,0.)
    for h in range(n-1):
        pref=[*range(2,h+2),1,0,*range(h+2,n)]
        for B in range(n+1):
            yes,no,bound=capacity_witness(n,0,1,pref,B)
            u,plus=fallback(yes,0,1,pref,B)
            v,minus=fallback(no,0,1,pref,B)
            unknowns=ranks[:,pref[:h]]>ranks[:,0,None]
            outcome=(prior[:,0,1]|(unknowns.sum(1)<B)).astype(float)
            check(bound,solve(outcome,fixed=True),u-v)
            assert plus[0]==minus[0] and np.all(plus[max(n-B-1,0):]==1)
    return dict(n=n,orders=m,matrices=13,fallbacks=(n-1)*(n+1),lp_error=max(errors))

if __name__=='__main__':
    rows=[]
    for n in range(2,6):
        result=run(n)
        rows.append(result);print(result,flush=True)
    (DST/'joint_check.json').write_text(json.dumps(rows,indent=2)+'\n')

