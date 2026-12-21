"""Direct minimax LP for the acquisition price of sharing confidence levels.

All 2-column binary tables via row histograms, no free grades, denominator
max(m,1). A terminal decoder for threshold loss can take a right endpoint
of a compatible success interval. Under absolute loss use an integer median.
The decoder is allowed to randomize independently for each requirement.
Numerical upper bounds come from executing a feasible policy again. Lower
bounds use a dynamic program and all possible terminal decoder actions.
"""
from fractions import Fraction as F
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
import math,sys,time,csv
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from round_game import Game
import stats_io as io

TASKS=(F(1,16),F(1,6),F(1,4),F(3,8),F(9,20),'abs')
ROOT=io.RES/'confidence'


@dataclass
class Terminal:
    label:str
    # full table losses of each possible point estimate
    values:np.ndarray
    # terminal-state to decoder-choice incidences, likelihood-adjusted losses
    incidence:sparse.csr_matrix
    loss:sparse.csr_matrix
    owner:np.ndarray
    choices:np.ndarray


def terminal(g,z):
    """Build only undominated actions at each state by looking at support."""
    y=g.F.astype(int)
    # Important: not g.R, which includes errors of the other endpoint.
    m=np.array([max(1,a[1]+a[3]) for a in g.tables])
    if z=='abs':
        vals=np.abs(y[:,None]-np.arange(g.n+1))/m[:,None]
    else:
        a,b=z.numerator,z.denominator
        endpoints=np.unique(y*b+a*m)
        vals=(np.abs(y[:,None]*b-endpoints)>a*m[:,None]).astype(float)
    lik=g.likelihood.tocsc()
    owner=[]; keep=[]
    for j in range(g.L):
        cols=lik.indices[lik.indptr[j]:lik.indptr[j+1]]
        sub=vals[cols]
        if z=='abs':
            take=np.unique(y[cols])
        else:
            profiles,take=np.unique(sub.T,axis=0,return_index=True)
            # Dominated terminal estimates can be discarded; support sets are small.
            nondom=[]
            for k in np.argsort(profiles.sum(axis=1),kind='stable'):
                if any(np.all(profiles[d]<=profiles[k]) for d in nondom):continue
                nondom.append(k)
            take=take[nondom]
        assert len(take)
        owner.extend([j]*len(take));keep.extend(take)
    owner=np.array(owner);keep=np.array(keep)
    inc=sparse.csr_matrix((np.ones(len(keep)),(owner,np.arange(len(keep)))),shape=(g.L,len(keep)))
    cost=lik[:,owner].tocoo()
    cost.data*=vals[cost.row,keep[cost.col]]
    cost.eliminate_zeros()
    return Terminal(str(z),vals,inc,cost.tocsr(),owner,keep)


def lower(g,pr,terms,scale):
    """Bayes value with all terminal actions and backward induction."""
    v=np.zeros(g.I+g.L)
    for pi,t,r in zip(pr,terms,scale):
        # Re-evaluate using all point estimates, without the dominance pruning.
        v[g.I:]+=np.min(g.likelihood.T@(t.values*(pi/r)[:,None]),axis=1)
    # Each batch advances one level, except for direct absorption.
    depths=np.array([s[0] for s in g.states[:g.I]])
    for d in range(g.horizon-1,-1,-1):
        part=np.flatnonzero(depths==d)
        if not len(part):continue
        a,b=g.split[part[0]],g.split[part[-1]+1]
        val=g.P[a:b]@v
        v[part]=np.minimum.reduceat(val,g.split[part]-a)
    return v[0]


def solve(g,terms,scale):
    J0=g.J
    I=g.I
    nlevels=len(terms)
    counts=[len(t.owner) for t in terms]
    col=J0+sum(counts)
    mat=sparse.block_diag([t.incidence for t in terms],format='csc')
    start=g.interior-g.flow[:I]
    A=sparse.bmat([[start,sparse.csc_matrix((I,sum(counts))),None],
                   [sparse.vstack([-g.flow[I:]]*nlevels),mat,sparse.csc_matrix((nlevels*g.L,1))]],format='csc')
    b=np.concatenate((g.start,np.zeros(g.L*nlevels)))
    losses=sparse.block_diag([t.loss/r for t,r in zip(terms,scale)],format='csc')
    m=losses.shape[0]
    B=sparse.hstack([sparse.csc_matrix((m,J0)),losses,-np.ones((m,1))],format='csc')
    obj=np.zeros(col+1);obj[-1]=1
    fit=linprog(obj,A_ub=B,b_ub=np.zeros(m),A_eq=A,b_eq=b,bounds=(0,None),
                method='highs-ds',options={'dual_feasibility_tolerance':1.e-9,
                 'primal_feasibility_tolerance':1.e-9,'threads':1,'time_limit':180})
    if not fit.success:
        raise ArithmeticError((fit.status,fit.message,g.n,g.W,g.horizon,[a.label for a in terms]))
    pi=np.maximum(0.,-fit.ineqlin.marginals.reshape(nlevels,-1))
    assert pi.sum()>.999
    pi/=pi.sum()
    lo=lower(g,pi,terms,scale)
    # Re-execute a normalized policy even when LP flow equations are approximate.
    _,draw,prob=g.reconstruct(fit.x[:J0],np.zeros(g.L))
    pos=J0;hi=0.;extras={};primitives=[]
    for i,(t,size,r) in enumerate(zip(terms,counts,scale)):
        y=np.maximum(0,fit.x[pos:pos+size])
        pos+=size
        amount=(t.incidence@y)[t.owner]
        y=np.divide(y,amount,out=np.zeros_like(y),where=amount>0)
        empty=(t.incidence@y)==0
        y[t.incidence.indptr[:-1][empty]]=1
        np.testing.assert_allclose(t.incidence@y,1.,rtol=1.e-12)
        p=y*prob[t.owner]
        risk=np.asarray(t.loss@p)
        extras[t.label]=risk.max()
        hi=max(hi,risk.max()/r)
        primitives.append((y,risk))
    assert lo<=fit.fun+1.e-6 and fit.fun<=hi+1.e-6 and lo<=hi+1.e-8,(lo,fit.fun,hi)
    assert hi-lo<=5.e-5,(g.n,g.W,g.horizon,[t.label for t in terms],hi,lo)
    return dict(lo=lo,hi=hi,gap=hi-lo,program=fit.fun,steps=fit.nit,variables=len(obj),
                active_prior=np.count_nonzero(pi>1e-10),components=' '.join('%s=%.10g'%(s,v) for s,v in extras.items()))


def run(n,w,b,mode='all'):
    t0=time.monotonic()
    g=Game(n,b,w)
    terms=[terminal(g,z) for z in TASKS]
    out=[]
    print('game',g.I,g.J,g.L,len(g.tables),[len(t.choices) for t in terms],time.monotonic()-t0)
    def one(idx,scale,kind):
        st=time.monotonic()
        case=[terms[i] for i in idx]
        z=solve(g,case,scale)
        label=' '.join(t.label for t in case)
        r=dict(n=n,W=w,b=b,kind=kind,tasks=label,**z,
               states=g.I,edges=g.J,terminal=g.L,tables=len(g.tables),seconds=time.monotonic()-st)
        out.append(r)
        print(kind,label,round(z['lo'],8),round(z['hi'],8),round(r['seconds'],3),round(time.monotonic()-t0,2))
        return r
    base=[one([i],[1.],'single') for i in range(len(TASKS))]
    assert all(z['lo']>0 for z in base)
    for i in range(4):assert base[i]['hi']+5e-6>=base[i+1]['lo']
    if mode!='basic':
        for idx in [list(range(5)),list(range(6)),*list(combinations(range(6),2))]:
            if mode=='joint' and len(idx)==2:continue
            # Denominators use upper endpoints, so z.lo is a lower bound on true cost.
            z=one(idx,[base[i]['hi'] for i in idx],'reuse')
            z['lo_ratio']=max(1.,z['lo'])
            z['hi_ratio']=z['hi']*max(base[i]['hi']/base[i]['lo'] for i in idx)
            assert z['hi_ratio']>=1-1.e-7
    ROOT.mkdir(exist_ok=True,parents=True)
    tag=f'game_{n}_{w}_{b}'+('' if mode=='all' else '_'+mode)
    path=ROOT/(tag+'.csv')
    if path.is_file():raise FileExistsError(path)
    io.write('confidence/'+tag+'.csv',out)
    print('verified',tag,len(out),time.monotonic()-t0)


if __name__=='__main__':
    n,w,b=map(int,sys.argv[1:4])
    mode=sys.argv[4] if len(sys.argv)>4 else 'all'
    for r in ([1,2,3,4,n] if b==0 else [b]):
        if n==4 and b==0 and r==4 and (ROOT/f'game_{n}_{w}_{r}.csv').exists():continue
        run(n,w,r,mode)

