"""Finite, symmetric minimax problem for arbitrary batched grades of one pair.

A state consists of the numbers of rows observed as Y0,Y1,X0,X1 and
X0Y0,X0Y1,X1Y0,X1Y1. No bit is free and a test on X costs W.
Sampling a uniform permutation at the start loses nothing for minimax risk.
Use independent fair bits as a reference law, with full support. Conditional
transition probabilities are rational for that law. The likelihood ratio of
the transcript under each fixed histogram is a function of the final state.

One conic solve supplies action and terminal flows and a dual prior. We then
extract a policy and compute its risk anew at every histogram, and evaluate
the Bayes risk at this prior by a separate Bellman recursion. Floating-point
brackets are numerical checks, not interval arithmetic.
"""
import math,itertools,functools,time,sys
from collections import Counter,defaultdict
import numpy as np
from scipy import sparse
import stats_io as io

START=(0,)*8


@functools.lru_cache(maxsize=None)
def histograms(n,m):
    if m==1:return ((n,),)
    return tuple((j,)+v for j in range(n+1) for v in histograms(n-j,m-1))


def multinomial(h):
    return math.factorial(sum(h))//math.prod(map(math.factorial,h))


def prices(h,W):
    return h[0]+h[1]+W*(h[2]+h[3])+(W+1)*sum(h[4:])


def actions(h,n,W,horizon,single):
    """Selections among the four half-observed groups, fresh Y, X or pair."""
    free=n-prices(h,W)
    unknown=n-sum(h)
    assert free<=unknown
    for a in itertools.product(*(range(min(v,free//w)+1) for v,w in zip(h[:4],[W,W,1,1]))):
        used=W*sum(a[:2])+sum(a[2:])
        if used>free or (single and sum(a)>1):continue
        for both in range(1+(free-used)//(1+W)):
            if single and both:continue
            rem=free-used-(1+W)*both
            for x in range(1+rem//W):
                y0=rem-W*x if horizon==1 else 0
                for y in range(y0,rem-W*x+1):
                    b=a+(y,x,both)
                    if not sum(b) or (single and sum(b)!=1):continue
                    yield b


def transitions(h,b):
    """Group the response strings by their resulting partial histogram."""
    base=tuple(h[j]-b[j] for j in range(4))
    pattern=Counter()
    for z in itertools.product(*(range(u+1) for u in b[:6])):
        y=x=0
        halves=(base[0]+b[4]-z[4],base[1]+z[4],base[2]+b[5]-z[5],base[3]+z[5])
        joint=(h[4]+b[0]-z[0]+b[2]-z[2],h[5]+b[1]-z[1]+z[2],
               h[6]+z[0]+b[3]-z[3],h[7]+z[1]+z[3])
        copies=math.prod(math.comb(c,k) for c,k in zip(b,z))
        for t in histograms(b[6],4):
            dest=halves+tuple(j+k for j,k in zip(joint,t))
            pattern[dest]+=copies*multinomial(t)
    total=2**(sum(b)+b[-1])
    assert sum(pattern.values())==total
    return {state:amount/total for state,amount in pattern.items()}


def likelihood(state,n):
    """Exact count of completions per full histogram for one labeled path."""
    unasked=n-sum(state)
    result=Counter()
    supports=[(0,2),(1,3),(0,1),(2,3)]
    for vals in itertools.product(*(range(c+1) for c in state[:4])):
        z=list(state[4:])
        for (i,j),size,count in zip(supports,state[:4],vals):
            z[i]+=size-count;z[j]+=count
        ways=math.prod(math.comb(c,k) for c,k in zip(state,vals))
        for full in histograms(unasked,4):
            result[tuple(a+b for a,b in zip(z,full))]+=ways*multinomial(full)
    known=sum(state)+sum(state[4:])
    assert sum(result.values())==2**(2*n-known)
    return {k:(z*2**known)/multinomial(k) for k,z in result.items()}


class Game:
    def __init__(self,n,horizon,w=1):
        self.n=n;self.W=w;self.horizon=horizon
        assert 1<=horizon<=n and 1<=w
        current={(0,START)}
        self.states=[]; self.choices=[];self.after=[];self.owner=[]
        terminal=set()
        used=set()
        while current:
            future=set()
            for depth,h in sorted(current):
                assert (depth,h) not in used
                used.add((depth,h)); idx=len(self.states)
                self.states.append((depth,h))
                first=len(self.after)
                for act in actions(h,n,w,horizon-depth,horizon==n):
                    child={}
                    for h1,p in transitions(h,act).items():
                        cost=prices(h1,w)
                        assert cost<=n and cost>prices(h,w) and sum(h1)<=n
                        if cost==n:
                            target=(horizon,h1)
                            terminal.add(target)
                        else:
                            target=(depth+1,h1)
                            assert depth+1<horizon
                            future.add(target)
                        child[target]=p
                    self.after.append(child);self.choices.append(act);self.owner.append(idx)
                assert len(self.after)>first
            current=future
        self.L=len(terminal);self.I=len(self.states);self.J=len(self.after)
        self.states+=sorted(terminal)
        lookup={h:i for i,h in enumerate(self.states)}
        rr=[];cc=[];dd=[]
        for j,links in enumerate(self.after):
            for h,p in links.items():
                rr.append(lookup[h]);cc.append(j);dd.append(p)
        self.flow=sparse.csc_matrix((dd,(rr,cc)),shape=(len(self.states),self.J))
        self.interior=sparse.csr_matrix((np.ones(self.J),(self.owner,np.arange(self.J))),shape=(self.I,self.J))
        self.owner=np.array(self.owner)
        self.tables=histograms(n,4)
        tags={t:i for i,t in enumerate(self.tables)}
        self.F=np.array([h[1] for h in self.tables],float)
        self.R=np.array([max(1,h[1]+h[3],h[2]+h[3]) for h in self.tables],float)
        ll=[];jj=[];vv=[]
        for j,(_,h) in enumerate(self.states[self.I:]):
            for t,v in likelihood(h,n).items():
                ll.append(tags[t]);jj.append(j);vv.append(v)
        self.likelihood=sparse.csr_matrix((vv,(ll,jj)),shape=(len(self.tables),self.L))
        self.loss=sparse.diags(n/self.R**2)@self.likelihood
        self.split=self.interior.indptr
        assert self.split[-1]==self.J
        self.P=self.flow.T.tocsr()
        self.start=np.zeros(self.I);self.start[0]=1

    def bayes(self,prior):
        """Minimum weighted MSE at a supplied distribution over count tables."""
        h=self.loss.T@prior
        u=self.loss.T@(prior*self.F)
        w=self.loss.T@(prior*self.F**2)
        est=np.divide(u,h,out=np.zeros_like(h),where=h>0)
        values=np.zeros(self.L+self.I)
        values[self.I:]=np.maximum(0.,w-est*u)
        chosen=np.zeros(self.I,dtype=int)
        for i in range(self.I-1,-1,-1):
            a,b=self.split[i:i+2]
            legal=self.P[a:b]@values
            z=legal.argmin()
            values[i]=legal[z]
            chosen[i]=int(a+z)
        return values[0],chosen,est

    def reconstruct(self,flows,estimate):
        """Execute a feasible Markov policy and evaluate it from scratch."""
        mass=np.zeros(self.L+self.I)
        mass[0]=1
        draw=np.zeros(self.J)
        for i in range(self.I):
            a,b=self.split[i:i+2]
            weight=np.maximum(flows[a:b],0.)
            if not weight.sum():weight[:]=1.
            draw[a:b]=weight/weight.sum()
            if not mass[i]:continue
            cur=self.P[a:b]
            sub=draw[a:b]*mass[i]
            # Accumulate children without retaining a dense state-by-histogram tensor.
            np.add.at(mass,cur.indices,cur.data*np.repeat(sub,np.diff(cur.indptr)))
        p=mass[self.I:]
        np.testing.assert_allclose(self.likelihood@p,1.,rtol=5e-12,atol=4e-15)
        assert abs(sum(p)-1)<1.e-10
        r=self.loss.tocoo()
        risk=np.bincount(r.row,weights=(self.F[r.row]-estimate[r.col])**2*r.data*p[r.col],
                         minlength=len(self.tables))
        return risk,draw,p

    def solve(self,tol=1e-9):
        import cvxpy as cp
        flow=cp.Variable(self.J,nonneg=True)
        prob=cp.Variable(self.L,nonneg=True)
        first=cp.Variable(self.L,nonneg=True)
        second=cp.Variable(self.L,nonneg=True)
        bound=cp.Variable()
        risk=self.loss@second-2*cp.multiply(self.F,self.loss@first)+cp.multiply(self.F**2,self.loss@prob)
        constraint=risk<=bound
        rules=[self.interior@flow==self.start+self.flow[:self.I]@flow,prob==self.flow[self.I:]@flow,
               first<=self.n*prob,cp.SOC(prob+second,cp.vstack([2*first,prob-second]),axis=0),constraint]
        fit=cp.Problem(cp.Minimize(bound),rules)
        fit.solve(solver='CLARABEL',max_iter=240,tol_gap_abs=tol,tol_gap_rel=tol,tol_feas=tol)
        assert fit.status in ('optimal','optimal_inaccurate'),fit.status
        prior=np.maximum(0,constraint.dual_value)
        prior/=prior.sum()
        est=np.clip(np.divide(first.value,prob.value,out=np.zeros(self.L),where=prob.value>0),0,self.n)
        lo,chosen,be=self.bayes(prior)
        risk,opt,terminal=self.reconstruct(flow.value,est)
        best=np.zeros(self.J);best[chosen]=1
        bayes_t,_,_=self.reconstruct(best,be)
        np.testing.assert_allclose(prior@bayes_t,lo,atol=1.e-10)
        assert lo<=risk.max()+2.e-10
        return dict(lower=lo,upper=risk.max(),program=fit.value,status=fit.status,
                    prior=prior,risk=risk,opt=opt,est=est,terminal=terminal)


def run(n,w,b):
    start=time.time()
    z=Game(n,b,w)
    info=dict(n=n,W=w,b=b,states=z.I,actions=z.J,terminal=z.L,tables=len(z.tables),
                nonzero=z.flow.nnz,setup=time.time()-start)
    print(info,flush=True)
    res=z.solve()
    path=io.RES/'rounds'/f'game_{n}_{w}_{b}.npz'
    params={k:res[k] for k in ['prior','risk','est','opt','terminal']}
    np.savez(path,tables=z.tables,states=[(k,*h) for k,h in z.states],actions=z.choices,owner=z.owner,**params)
    info.update(**{k:res[k] for k in ['program','lower','upper','status']},seconds=time.time()-start,
                digest=io.digest(path),source=io.digest(__file__))
    print(info,flush=True)
    io.write('rounds/'+path.stem+'.csv',[info])
    return info


if __name__=='__main__':
    for code in sys.argv[1:]:
        n,w,b=map(int,code.split(','))
        for rounds in (range(1,n+1) if not b else [b]):
            run(n,w,rounds)
