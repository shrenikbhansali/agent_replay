"""How accurately a short table of average slate success recovers the entire curve.

Each predictor has a rational certificate independent of the LP solver.
The guarantee holds for uniform sampling without replacement from width T,
binary grades, and scores with ties resolved by a common uniform priority.
"""
from fractions import Fraction as Q
from math import comb
from functools import lru_cache
from pathlib import Path
import json,sys,os

@lru_cache(None)
def weights(t,k):
    assert 1<=k<=t
    return tuple(Q(comb(t-i,k-1),comb(t,k)) for i in range(1,t+1))

def check(t,k,coefs,tolerances):
    """Pure standard-library bound. Infinite population and curve fitting unnecessary."""
    w=weights(t,k)
    assert set(coefs)<=set(tolerances) and min(tolerances.values())>=0
    residual=list(w)
    for b,a in coefs.items():
        residual=[v-a*r for v,r in zip(residual,weights(t,b))]
    return sum(map(abs,residual))/2 + sum(tolerances[b]*abs(a) for b,a in coefs.items())

def estimate(coefs,observations):
    return Q(1,2)+sum(c*(observations[b]-Q(1,2)) for b,c in coefs.items())

def numeric(t,k,tolerances):
    """LP over differences of profiles around one-half. Positive dual coefficients
    multiply upper constraints. Use the dual only to propose a rational predictor.
    """
    import numpy as np
    from scipy.optimize import linprog
    items=list(sorted(tolerances))
    w=np.array(weights(t,k),float)
    basis=np.array([weights(t,b) for b in items],float)
    eps=np.array([tolerances[b] for b in items],float)
    res=linprog(-w,A_ub=np.vstack([basis,-basis]),b_ub=np.r_[eps,eps],bounds=(-.5,.5),
        method='highs-ds',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    if not res.success:raise ValueError(res.message)
    m=-res.ineqlin.marginals
    c={b:Q(f'{a:.11f}') for b,a in zip(items,m[:len(items)]-m[len(items):]) if abs(a)>1e-11}
    return -res.fun,c,res.x

def design(t,indices,digits=2,grid=True):
    eps=Q(1,2*10**(digits+2))
    tolerances={1:Q(0)}
    if grid:tolerances[2]=Q(0)
    tolerances.update({k:eps for k in indices if k not in tolerances})
    layers=[]
    for k in range(1,t+1):
        if k in tolerances:pred=tolerances[k];c={k:Q(1)}
        else:pred,c,_=numeric(t,k,tolerances)
        bound=check(t,k,c,tolerances)
        assert abs(float(bound)-float(pred))<1e-6
        layers.append(dict(k=k,coef={str(i):str(a) for i,a in c.items()},
            estimate_solver=float(pred),certificate=str(bound),error=float(bound)))
    chosen=max(layers,key=lambda z:z['error'])
    return dict(t=t,inputs={str(i):str(a) for i,a in tolerances.items()},predictors=layers,
             worst_k=chosen['k'],worst_error=chosen['error'])

def greedy(t,digits,grid=True):
    S=[t]
    ans=[]
    for _ in range(14):
        res=design(t,S,digits,grid)
        ans.append(res)
        if res['worst_error']<=.0005:break
        if res['worst_k'] in S:break
        S.append(res['worst_k'])
    return ans

def verify(p):
    obj=json.loads(Path(p).read_text())
    for name,d in obj.items():
        for res in d:
            t=res['t']
            eps={int(k):Q(v) for k,v in res['inputs'].items()}
            out=[]
            for k,row in enumerate(res['predictors'],1):
                assert row['k']==k
                c={int(b):Q(v) for b,v in row['coef'].items()}
                value=check(t,k,c,eps)
                assert str(value)==row['certificate'] and float(value)==row['error']
                out.append(value)
            assert len(out)==t and max(out)==out[res['worst_k']-1] and float(max(out))==res['worst_error']
    return obj

def produce(t):
    S=[2**i for i in range(1,t.bit_length()) if 2**i<=t]
    groups=dict(dyadic=[design(t,S,grid=False),design(t,S)],
         endpoints=[design(t,[8,16,32],grid=False)],
         prefix=[design(t,list(range(3,k+1))) for k in (4,8,12,16,24) if k<t],
         greedy=greedy(t,2),grid_free=greedy(t,2,False))
    for key,d in groups.items():
        print(key,[(len(z['inputs']),z['worst_k'],round(100*z['worst_error'],5)) for z in d],flush=True)
    p=Path(os.environ['RANK_PRIVATE'])/f'short_{t}.json'
    p.write_text(json.dumps(groups,indent=2)+'\n')
    assert verify(p)==groups

if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg.endswith('.json'):verify(arg)
        else:produce(int(arg))
