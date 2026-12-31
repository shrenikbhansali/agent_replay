"""Value of knowing the distribution of same-size sets given every pair exposure.

All utilities in [0,1]. The exported primal and dual witnesses can be checked
without solving any optimization problem or trusting a solver's objective.
"""
import sys,os,json,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from rank2.balanced import incidence,menus
from rank2.round_fit import payoff
from rank2.encode import sig
from rank2.mt_eval import choose

TOL=1.e-7
OPTIONS=dict(primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9)

@lru_cache(None)
def setup(t,k):
    g=menus(t,k)
    return g,*incidence(t,g,2)

def norm(x):
    assert np.isfinite(x).all() and np.min(x)>-1.e-8 and abs(np.sum(x)-1)<1.e-7
    y=np.maximum(x,0)
    return y/y.sum()

def check(x):
    assert np.isfinite(x).all() and np.min(x)>=0 and abs(x.sum()-1)<1.e-10
    return x

def exact(w,y,x,g):
    assert np.isin(y,[0.,1.]).all()  # float32 caching is lossless here
    return np.einsum('i,ijm->mj',w,payoff(y,x,g)[0])

def separate(U,pi,t,k):
    """Supremum over balanced designs for each possible recommendation."""
    g,A,b=setup(t,k)
    m=U@pi
    for j,field in enumerate(U.T):
        diff=field-m
        r=linprog(-diff,A_eq=A,b_eq=b,method='highs-ds',options=OPTIONS)
        assert r.success,r.message
        w=norm(r.x)
        dual=-r.eqlin.marginals
        upper=b@dual+max(0.,max(diff-A.T@dual))
        assert np.max(abs(A@w-b))<1.e-8 and abs(upper-w@diff)<TOL
        yield j,w,dual,float(upper)

def master(M):
    """Finite-row minimax. No sign restriction imposed on the value."""
    n,j=M.shape
    cost=np.r_[np.zeros(j),1.]
    r=linprog(cost,A_ub=np.column_stack([M,-np.ones(n)]),b_ub=np.zeros(n),
              A_eq=(1-cost)[None],b_eq=[1.],bounds=[(0,None)]*j+[(None,None)],
              method='highs-ds',options=OPTIONS)
    assert r.success,r.message
    pi=norm(r.x[:-1])
    mass=norm(-r.ineqlin.marginals)
    lower=float(min(mass@M))
    assert abs(lower-max(M@pi))<TOL
    return pi,mass,lower

def solve(U,t,k=4,limit=24,log=False):
    """Row generation. Even at the iteration limit we keep both valid witnesses."""
    g,A,b=setup(t,k)
    m,J=U.shape
    assert m==len(g) and np.isfinite(U).all()
    W=[(j,np.ones(m)/m) for j in range(J)]
    def row(j,w):
        f=w@U
        return f[j]-f
    M=np.stack([row(j,w) for j,w in W])
    trace=[];clock=time.monotonic()
    for it in range(limit):
        pi,mass,lower=master(M)
        response=list(separate(U,pi,t,k))
        upper=max(h for _,_,_,h in response)
        trace.append([lower,upper])
        if log:print('iteration',it,lower,upper,round(time.monotonic()-clock,2),flush=True)
        assert upper>=lower-TOL
        if upper-lower<=TOL or it+1==limit:break
        add=[(j,w) for j,w,d,h in response if h>lower+TOL/2]
        assert add
        W.extend(add)
        M=np.concatenate((M,np.stack([row(j,w) for j,w in add])))
    # Keep separate rows even for the same recommendation. Their weighted mean
    # is also pair balanced, and splitting them cannot change the value.
    rows=[]
    for l in np.flatnonzero(mass):
        j,w=W[l]
        ids=np.flatnonzero(w)
        rows.append(dict(j=j,mass=float(mass[l]),support=len(ids),
                 w=[[int(i),float(w[i])] for i in ids] if len(ids)<m else 'uniform',
                 average=(w@U).tolist()))
        if len(ids)==m:assert np.allclose(w,1/m,rtol=0,atol=1.e-12)
    obj=dict(t=t,k=k,U=sig(U),iterations=len(trace),trace=trace,rows=rows,
             pi=pi.tolist(),dual=[d.tolist() for _,_,d,h in response],
             lower=lower,upper=upper,tight=bool(upper-lower<=TOL))
    obj['certificate']=verify(U,obj)[0]
    return obj

def distribution(row,m):
    w=np.empty(m)
    if row['w']=='uniform':w[:]=1./m
    else:
        w[:]=0
        for i,value in row['w']:
            assert 0<=i<m and w[i]==0 and value>0
            w[i]=value
    assert np.count_nonzero(w)==row['support']
    return check(w)

def verify(U,rec):
    """Reconstruct the lower bound and dual majorants from sparse witnesses."""
    g,A,b=setup(rec['t'],rec['k'])
    assert rec['U']==sig(U)
    m,J=U.shape
    assert m==len(g) and J==len(rec['pi'])==len(rec['dual'])
    pi=check(np.array(rec['pi']))
    mass=check(np.array([r['mass'] for r in rec['rows']]))
    joint=np.zeros((m,J))
    residual=0.
    for rho,row in zip(mass,rec['rows']):
        j=row['j'];w=distribution(row,m)
        assert 0<=j<J and np.max(abs(w@U-row['average']))<1.e-10
        residual=max(residual,float(np.max(abs(A@w-b))))
        joint[:,j]+=rho*w
    assert residual<1.e-8 and abs(joint.sum()-1)<1.e-10
    advantage=(U*joint).sum()-joint.sum(1)@U
    dual=np.asarray(rec['dual']).T
    violation=np.maximum(0.,np.max(U-(U@pi)[:,None]-A.T@dual,axis=0))
    majorant=b@dual+violation
    lo=float(min(advantage));hi=float(max(majorant))
    assert np.max(violation)<1.e-7 and hi>=lo-1.e-8
    assert max(abs(lo-rec['lower']),abs(hi-rec['upper']))<1.e-9
    return dict(residual=residual,dual_excess=float(max(violation)),
                gap=hi-lo,advantage=advantage.tolist(),majorant=majorant.tolist(),
                supports=[int(np.count_nonzero(x)) for x in joint.T]),joint

def witness(x,y,g,joint,pi,p,u,offset):
    """Conditional item-level contrasts under a *historically fixed* joint design."""
    subset=joint.sum(1)>0
    z=joint[subset];menus=g[subset]
    raw,oracle,h=payoff(y,x,menus)
    alt=payoff(y,offset,menus)[0]
    m=z.sum(1)
    chosen=np.einsum('ijm,mj->i',raw,z)
    field=raw@m
    corrected=alt@m
    assert np.all(chosen<=oracle@m+1.e-7)
    out={'informed':chosen,'oracle':oracle@m,'H':h@m,'minimax':field@pi,'P':field[:,p],
         'uniform':field[:,u],'offsetP':corrected[:,p]}
    for j in range(x.shape[2]):
        out[f'raw{j}']=field[:,j]
        out[f'offset{j}']=corrected[:,j]
    rows={**out,**{'vs_'+k:chosen-v for k,v in out.items() if k!='informed'}}
    assert np.allclose(rows['vs_minimax'],np.column_stack([rows[f'vs_raw{j}']
        for j in range(x.shape[2])])@pi)
    return rows

def test():
    from rank2.exposure import panel16
    rng=np.random.default_rng(13)
    for t,k in [(6,3),(8,4),(8,2),(4,4)]:
        g=setup(t,k)[0]
        U=rng.uniform(size=(len(g),4))
        z=solve(U,t,k)
        assert z['tight']
        if k==2 or t==k:assert abs(z['upper'])<1.e-8
        verify(U,json.loads(json.dumps(z)))
        v=solve(np.ones_like(U),t,k)
        assert v['tight'] and abs(v['lower'])<1.e-10
    rows=list(panel16())
    y=np.array([q[0] for q in rows])
    x=-np.argsort(np.array([q[1:] for q in rows]),axis=2).transpose(0,2,1)
    g=setup(16,4)[0];w=np.full(4,.25)
    U=exact(w,y,x,g);z=solve(U,16)
    _,joint=verify(U,z)
    assert z['tight'] and abs(z['lower']-.125)<TOL and np.allclose(z['pi'],.5)
    v=witness(x,y,g,joint,z['pi'],0,1,x)
    assert abs(w@v['vs_minimax']-.125)<TOL
    print('PASS synthetic 12.5pp',z['lower'],z['upper'])

def pilot():
    from rank2.expansion import aux_grades,order,sha,AUX,save
    from rank2.identity_aux import read_tables,restrict
    from rank2.round_fit import historical_fields
    from rank2.menu import offsets
    from rank2.expansion_check import validate,read,OUT
    assert validate()==read(OUT)
    cases,systems,_=read_tables(aux_grades(),read(AUX)['panels'])
    g=setup(20,4)[0]
    out={}
    for name,(a,b) in cases.items():
        a,b=restrict(a,systems),restrict(b,systems)
        seq=order(a)
        y=a.y[:,seq];x=a.scores[:,seq]
        bx=b.scores[:,seq]
        p=historical_fields(x,y,a.w)[0]
        U=exact(a.w,y,x,g)
        z=solve(U,20,log=True)
        _,joint=verify(U,z)
        u=int(choose(U.mean(0)))
        offset=np.stack([offsets(x[:,:,j],bx[:,:,j],y,a.w)[0] for j in range(x.shape[2])],axis=2)
        v=witness(bx,b.y[:,seq],g,joint,z['pi'],p,u,offset)
        avg={k:float(100*b.w@r) for k,r in v.items()}
        worst=min(avg[f'vs_raw{j}'] for j in range(x.shape[2]))
        out[name]=dict(game=z,p=p,u=u,avg=avg,worst=worst)
        print('verified',name,z['lower']*100,worst,flush=True)
    save(Path(os.environ['RANK_PRIVATE'])/'gap_pilot.json',dict(job=os.environ['SLURM_JOB_ID'],
          code=sha(Path(__file__)),study=sha(OUT),panels=out))
    print('PASS',len(out))
if __name__=='__main__':dict(test=test,pilot=pilot)[sys.argv[1]]()
