"""Independent optimization over pairs of full ranking distributions, without prescribed m."""
import numpy as np
from scipy.optimize import linprog
from itertools import permutations
from lesson_cycle import polar,expected,empirical_cycle,probability,traverse
from lesson_flow import topology,flat,pl,price,optimize,probs,margins
from skill_nouns import DST
import json

def compare(v,w):
    delta=abs(np.asarray(v)-w).max()
    assert delta<1e-8,(delta,v,w)
    return float(delta)

def run(n,seed=238):
    rng=np.random.default_rng(seed+n)
    allpi=np.array(list(permutations(range(n))),int)
    perm=len(allpi)
    prefix=np.cumsum(1<<allpi,axis=1)
    hits=1<<np.arange(n,dtype=int)
    pos=np.argsort(allpi,axis=1)
    single=(pos[:,:,None]==np.arange(n)).reshape(perm,-1).T
    universe=np.arange(1<<n)
    surv=((prefix[:,None,:]&universe[None,:,None])==0).reshape(perm,-1).T.astype(float)
    pair=np.block([[np.ones((1,perm)),np.zeros((1,perm))],[np.zeros((1,perm)),np.ones((1,perm))],[surv,-surv]])
    cost=np.r_[1.,1.,np.zeros(len(surv))]
    errors=[];examples=[]
    for k in range(4):
        p=rng.dirichlet(np.full(n,0.3))
        q=rng.dirichlet(np.full(n,0.4))if k<3 else rng.normal(size=n)
        # Direct construction of the expected stopping reward from full orders.
        value=np.sum((pos[:,:,None]>=pos[:,None,:])*p[:,None]*q[None,:],axis=(1,2))
        ans=linprog(-np.r_[value,-value],A_eq=pair,b_eq=cost,method='highs')
        opt=linprog(-value,A_eq=single,b_eq=np.ones(len(single))/n,method='highs')
        assert opt.success and ans.success
        pi,area=polar(p,q)
        plus=np.array([traverse(pi,a,1)for a in range(n)])
        minus=np.array([traverse(pi,a,-1)for a in range(n)])
        assert np.all(np.sort(np.cumsum(1<<plus,1),axis=0)==np.sort(np.cumsum(1<<minus,1),axis=0))
        f=np.mean([expected(p,q,a)for a in plus])
        b=np.mean([expected(p,q,a)for a in minus])
        errors.extend((compare(f-b,-ans.fun),compare(f,-opt.fun),compare(f-b,area),
                       compare(2*f,q.sum()+p@q+area)))
        if k==0:examples.append(dict(p=p.tolist(),q=q.tolist(),gain=float(area),plus=f,minus=b))
        i,j=np.indices((n,n))
        val=probability(np.broadcast_to(pi,(n,n,n)),i,j)
        res=np.argsort(plus,axis=1)
        errors.append(compare(val,(res[:,:,None]>=res[:,None,:]).mean(0)))
    return dict(n=n,orders=perm,pairs=4,program_error=max(errors),example=examples[0])

def ope(n):
    rng=np.random.default_rng(235+n)
    mask,bit,member,depth,s,a,t=topology(n)
    # A genuinely set-dependent finish rule for every hidden realization.
    prices=rng.normal(size=member.shape)
    base=flat(n); f=optimize(prices)
    worst=maxratio=0.;ntrial=0
    # Enumerate *logger* trajectories. No candidate rollout is used to compute the estimate.
    orders=np.array(list(permutations(range(n))))
    allsets=np.c_[np.zeros(len(orders),int),np.cumsum(1<<orders,axis=1)]
    weights=np.prod(probs(f)[allsets[:,:-1],orders],axis=1)
    for _ in range(100):
        finish=(member@rng.uniform(size=n))>rng.uniform(.1,.9)*n
        utility=rng.uniform(size=1<<n)
        K=rng.integers(1,n+1)
        alive=(~finish[allsets])&(depth[allsets]<K)
        ilast=alive.sum(1)-1
        ids=np.arange(len(orders))
        parent=allsets[ids,ilast]
        last=orders[ids,ilast]
        child=parent|(1<<last)
        ratio=f[parent,last]/base[parent,last]
        r=utility[child]
        worst=max(worst,compare((ratio*r).mean(),weights@r),compare(ratio.mean(),1.),
                  compare((ratio*(r-ilast)).mean()+ilast.mean(),weights@r))
        assert np.all(ratio<=np.minimum(ilast+1,n-ilast)+1e-10)
        maxratio=max(maxratio,ratio.max());ntrial+=1
    return dict(n=n,tests=ntrial,maxratio=maxratio,err=worst)
def uniform_bound(n):
    # The tight bound when every unordered prefix is uniform, a smaller class.
    masks,bit,member,depth,s,a,t=topology(n)
    P=price(member[:,0],member[:,1].astype(float))
    top=optimize(P)
    val=(P*top).sum()
    expected_bound=1-(n*n//4)/(n*(n-1))
    compare(val,expected_bound)
    return dict(n=n,observed=val,bound=expected_bound)
if __name__=='__main__':
    out={}
    for t,g,h in [('angular',run,5),('importance',ope,6),('uniform',uniform_bound,8)]:
        out[t]=[]
        for n in range(2,h+1):
            r=g(n);out[t].append(r)
            print(t,{s:v for s,v in r.items()if s!='example'},flush=True)
    (DST/'cycle_check.json').write_text(json.dumps(out,indent=2)+'\n')
