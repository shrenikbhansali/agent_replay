"""Independent tests of the policy edit. Run on CPU via jobs/cpu.sh."""
import numpy as np
from scipy.optimize import linprog
from itertools import permutations
import sys, json
from lesson_flow import (topology,layer,order_flow,rotations,flat,pl,optimize,margins,
                         probs,sample,price,expected,survival,exposure,additive)
from skill_nouns import DST
def verify(n,seed):
    rng=np.random.default_rng(seed)
    m=1<<n
    masks,bits,member,d,s,a,t=topology(n)
    orders=np.array(list(permutations(range(n))),int)
    sets=np.c_[np.zeros(len(orders),int),np.cumsum(1<<orders,axis=1)]
    def law(flow):
        return np.prod(probs(flow)[sets[:,:-1],orders],axis=1)
    # Compare the chain solver with a linear program over whole permutations.
    # Encode all hit sets and survival times directly, not edge or prefix masses.
    hit=np.arange(m)
    censor=(sets[:,None,:]&hit[None,:,None])==0
    mat=censor.reshape(len(orders),-1).T.astype(float)
    rank=np.linalg.matrix_rank(mat)
    gap=err=0.
    for P in [flat(n),pl(np.exp(rng.normal(0,.7,n)))]:
        prior=law(P)
        assert np.allclose(margins(P),np.bincount(sets.ravel(),weights=np.repeat(prior,n+1)))
        b=mat@prior
        # Negative, nonmonotone arbitrary individual learner utilities.
        u=rng.normal(size=(m,m))
        k=int(rng.integers(2,n+1))
        p=rng.dirichlet(np.ones(m))
        goal=np.zeros_like(P)
        utility=np.zeros(len(orders))
        for i in hit:
            goal+=p[i]*price((masks&i)>0,u[i],k)
            term=np.minimum(censor[:,i].sum(1),k)
            utility+=p[i]*(u[i,sets[np.arange(len(orders)),term]]-u[i,0])
            assert np.max(abs(survival(P,i)-censor[:,i].T@prior))<1e-9
        ans=linprog(-utility,A_eq=mat,b_eq=b,method='highs')
        assert ans.success
        for tech in (['assignment','lp'] if P is flat(n) else ['lp']):
            f=optimize(goal,base=P if tech=='lp'else None)
            j=law(f)
            err=max(err,np.max(abs(b-mat@j)),abs(1-j.sum()),abs(expected(f,goal)-utility@j))
            gap=max(gap,abs(-ans.fun-expected(f,goal)),expected(P,goal)-expected(f,goal))
            assert err<1e-8 and gap<1e-8,(tech,n,gap,err)
    # Check dimension of the kernel for fixed row and column masses.
    inc=np.zeros((m*2,len(s)));e=np.arange(len(s))
    inc[s,e]=inc[t+m,e]=1
    dim=len(e)-np.linalg.matrix_rank(inc)
    assert dim==(n-4)*2**(n-1)+n+2
    assert rank==m-n
    ans=dict(n=n,worlds=m,orders=len(orders),rank=int(rank),gap=gap,err=err,dimension=int(dim))
    if n<=4:
        good=0
        R=optimize(rng.normal(size=(m,n)))
        P0,P1=law(flat(n)),law(R)
        for g in range(1<<m):
            solved=(g>>masks)&1
            if not np.all(solved[s]<=solved[t]):continue
            ok=solved[sets]
            assert np.max(abs((P0-P1)@ok))<1e-12
            good+=1
        assert good=={2:6,3:20,4:168}[n]
        ans['monotone_predicates']=good
    return ans

def witness(n):
    cycle=list(range(n))
    pos=order_flow(rotations(cycle))
    neg=order_flow(rotations(cycle[::-1]))
    assert np.allclose(margins(pos),margins(neg))
    good=exposure(pos,1)[n-1]
    bad=exposure(neg,1)[n-1]
    assert np.allclose([good,bad],[(n-1)/n,1/n])
    return dict(n=n,exposure=[good,bad],accuracy_gap=(good-bad)*.5)
def montecarlo(seed,n=5):
    rng=np.random.default_rng(seed)
    world=np.array([0.,0.,0.,1.,1.])
    hit=24
    utility=rng.normal(size=n)
    price1=additive(world,utility)
    exact=optimize(price1)
    draws=rng.random((50000,n))
    orders=np.array([sample(exact,d)for d in draws])
    pos=np.cumsum(1<<orders,axis=1)
    emp=np.bincount(pos.flatten(),minlength=1<<n)/len(orders)
    err=np.max(abs(emp[1:]-margins(exact)[1:]))
    visible=(np.c_[np.zeros(len(orders),int),pos[:,:-1]]&hit)==0
    utility_draws=np.sum(utility[orders]*visible,axis=1)
    se=np.std(utility_draws)/np.sqrt(len(orders))
    delta=abs(utility_draws.mean()-expected(exact,price1))
    assert err<.012 and delta<5*se+1e-10
    return dict(draws=len(draws),err=err,delta=delta,se=se)
def run():
    records=[]
    for n in range(2,6):
        info=verify(n,233+n);print(info,flush=True)
        records.append(info)
    w=[witness(i)for i in (3,4,5,6,8,10,12)]
    mc=montecarlo(233)
    print('witness',w[0],w[-1],'mc',mc)
    (DST/'flow_check.json').write_text(json.dumps(dict(enumeration=records,witness=w,mc=mc),indent=2)+'\n')
if __name__=='__main__':run()
