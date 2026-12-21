"""Precompute a worst-case audit plan for a finite channel or feasible action graph.

The planner sees the supports and score functions. It does not see the hidden outcomes.
The estimate routine accepts a mapping of verified states for the sampled cases only.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import numpy as np


@dataclass(frozen=True)
class Projection:
    channel:np.ndarray       # observed symbols by admissible hidden states
    f:np.ndarray
    h:np.ndarray             # value paid per observed symbol
    residual:np.ndarray      # conditional mean residual on each state
    delta:float
    witness:np.ndarray       # equal-observation signed contrast
    kappa2:float             # worst conditional first-observation variance

    def validate(self,atol=2e-7):
        A=self.channel
        assert np.isfinite(A).all() and np.min(A)>=0
        assert np.allclose(A.sum(0),1,atol=atol)
        assert np.max(abs(self.f-A.T@self.h-self.residual))<=atol
        assert abs(np.max(abs(self.residual))-self.delta)<=atol
        assert np.max(abs(A@self.witness))<atol
        assert np.sum(abs(self.witness))<=1+atol
        assert abs(self.witness@self.f-self.delta)<=atol
        assert abs(self.kappa2-max(0.,np.max(A.T@self.h**2-(A.T@self.h)**2)))<=atol
        return True


def channel_projection(A,f):
    """General channel via uniform-norm linear programming, including dual witness."""
    from scipy.optimize import linprog
    A=np.asarray(A,dtype=float);f=np.asarray(f,dtype=float)
    m,n=A.shape
    assert n>0 and f.shape==(n,) and np.all(A>=0) and np.allclose(A.sum(0),1.)
    C=np.c_[np.vstack([A.T,-A.T]),-np.ones(2*n)]
    lp=linprog(np.r_[np.zeros(m),1.],A_ub=C,b_ub=np.r_[f,-f],bounds=[(None,None)]*m+[(0,None)],method='highs')
    if not lp.success:raise ArithmeticError(lp.message)
    h=lp.x[:-1]
    a,b=np.split(lp.ineqlin.marginals,2)
    v=Projection(A,f,h,f-A.T@h,float(lp.fun),a-b,
                 max(0.,np.max(A.T@h**2-(A.T@h)**2)))
    v.validate()
    return v


@lru_cache(None)
def cycles(left,right):
    """All unoriented simple cycles of K(left,right), stored in one orientation. Small alphabets only."""
    if left>5 or right>5:raise ValueError('For a large alphabet use channel_projection.')
    ans=set()
    for l in range(2,min(left,right)+1):
        for rows in permutations(range(left),l):
            if rows[0]!=min(rows):continue
            for cols in permutations(range(right),l):
                y=np.zeros(left*right,int)
                for k in range(l):
                    y[rows[k]*right+cols[k]]=1
                    y[rows[(k+1)%l]*right+cols[k]]=-1
                if y[np.flatnonzero(y)[0]]<0:y=-y
                ans.add(tuple(y))
    return np.array(sorted(ans)).reshape(-1,left*right)


def pair_projection(mask,f,refine=False):
    """Input mask and score are matrices. State IDs are in row-major order on feasible edges."""
    mask=np.asarray(mask,dtype=bool)
    assert mask.ndim==2 and mask.any()
    f=np.asarray(f,dtype=float)
    assert f.shape==mask.shape
    return _pair_cached(mask.shape,tuple(mask.flat),tuple(f[mask]),refine)


@lru_cache(40000)
def _pair_cached(shape,support,f_tuple,refine):
    left,right=shape
    present=np.array(support)
    u,v=np.where(present.reshape(shape));v+=left
    n=left+right
    m=len(u)
    W=np.zeros((n,m));W[u,np.arange(m)]=.5;W[v,np.arange(m)]=.5
    f=np.asarray(f_tuple)
    if np.ptp(f)==0:
        return Projection(W,f,np.full(n,f[0]),0*f,0.,0*f,0.)
    cand=cycles(left,right)
    valid=cand[~np.any(cand[:,~present],1)][:,present].astype(float)
    witness=np.zeros(m)
    if len(valid):
        valid/=np.abs(valid).sum(1,keepdims=True)
        values=valid@f
        j=np.argmax(abs(values));witness=valid[j]*np.sign(values[j])
    delta=max(float(witness@f),0.)
    # All-pairs difference constraints using the shortest feasible radius.
    distances=np.full((n,n),np.inf)
    np.fill_diagonal(distances,0.)
    distances[v,u]=f+delta
    distances[u,v]=-f+delta
    for k in range(n):
        distances=np.minimum(distances,distances[:,k,None]+distances[None,k,:])
    assert np.min(np.diag(distances))>=-1e-8
    # A shortest-path potential for the virtual zero source.
    phi=np.min(distances,0)
    if refine:
        # Lexicographic second criterion. Minimize maximum endpoint contrast.
        from scipy.optimize import linprog
        difference=W.T.copy()
        difference[:,left:]*=-1
        matrix=np.c_[np.vstack([W.T,-W.T,difference,-difference]),
                     np.r_[np.zeros(2*m),-np.ones(2*m)]]
        lp=linprog(np.r_[np.zeros(n),1.],A_ub=matrix,
                   b_ub=np.r_[f+delta,-f+delta,np.zeros(2*m)],bounds=[(None,None)]*(n+1),method='highs')
        if not lp.success:raise ArithmeticError(lp.message)
        h=lp.x[:-1]
    else:
        # Translate each component to minimize its largest endpoint difference for this potential.
        for a in range(n):
            idx=np.isfinite(distances[a])
            if a!=np.flatnonzero(idx)[0]:continue
            edges=idx[u]
            if not edges.any():continue
            z=(phi[u]+phi[v])[edges]
            phi[idx]-=(np.max(z)+np.min(z))*.25
        h=2*phi
        h[left:]*=-1
    diff=(h[u]-h[v])/2
    v=Projection(W,f,h,f-W.T@h,delta,witness,np.max(diff**2))
    v.validate()
    return v


@dataclass(frozen=True)
class Request:
    indices:np.ndarray
    unique:np.ndarray
    gamma:float


class AuditPlan:
    """With-replacement sampling, repeated indices receive their first verified answer."""
    def __init__(self,plans):
        self.plans=tuple(plans)
        self.n=len(self.plans)
        assert self.n>0
        self.delta=np.array([p.delta for p in self.plans])
        self.d=float(self.delta.mean())
        self.prob=self.delta/self.delta.sum() if self.d else self.delta
        self.H2=sum(p.kappa2 for p in self.plans)/self.n**2
        self.D2=sum(np.ptp(p.f)**2*.25 for p in self.plans)/self.n**2

    def bounds(self,budget):
        assert budget>=0 and int(budget)==budget
        leading=self.d/(1+np.sqrt(budget))
        return dict(delta=self.d,H=np.sqrt(self.H2),D=np.sqrt(self.D2),leading=leading,
                    upper=np.sqrt(leading**2+self.H2),lower=max(0.,leading-np.sqrt(self.D2)))

    def request(self,budget,rng,shrink=True):
        assert budget>=0 and int(budget)==budget
        if self.d==0 or not budget:
            idx=np.array([],dtype=int)
            return Request(idx,idx,0.)
        idx=rng.choice(self.n,size=budget,replace=True,p=self.prob)
        return Request(idx,np.unique(idx),np.sqrt(budget)/(1+np.sqrt(budget)) if shrink else 1.)

    def estimate(self,logs,request,reveals):
        assert len(logs)==self.n
        assert set(reveals)==set(request.unique)
        first=np.mean([p.h[i] for p,i in zip(self.plans,logs)])
        if len(request.indices)==0:return first
        adjustments=[]
        for i in request.indices:
            j=reveals[int(i)]
            plan=self.plans[i]
            assert plan.channel[logs[i],j]>0
            adjustments.append(plan.residual[j]/(self.n*self.prob[i]))
        return first+request.gamma*np.mean(adjustments)

    def actual(self,truth,budget,shrink=True):
        """Offline validation only. Exact risk over all first labels and sampled query indices."""
        assert len(truth)==self.n
        first_var=0.;resid=[]
        for p,z in zip(self.plans,truth):
            prob=p.channel[:,z]
            first_var+=max(0.,prob@p.h**2-(prob@p.h)**2)
            resid.append(p.residual[z])
        first_var/=self.n**2
        residual=float(np.mean(resid))
        gamma=0.
        var=0.
        if self.d>0 and budget:
            gamma=np.sqrt(budget)/(1+np.sqrt(budget)) if shrink else 1.
            pos=self.prob>0
            second_moment=np.sum(np.square(np.asarray(resid)[pos])/self.prob[pos])/self.n**2
            var=max(0.,second_moment-residual**2)*gamma**2/budget
        bias=(gamma-1)*residual
        return dict(bias=bias,first_var=first_var,resid_var=var,rmse=np.sqrt(bias**2+first_var+var),
                    expected_unique=np.sum(1-(1-self.prob)**budget))
