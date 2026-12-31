"""Exact lower and upper witnesses in the balanced, all-pairing recovery game."""
from fractions import Fraction as Q
from pathlib import Path
import sys,os,json
from rank2.short_table import weights,check,numeric

def dot(x,y):
    return sum((a*b for a,b in zip(x,y,strict=True)),Q(0))

def delta(word,c):
    y=list(map(int,word));t=len(y)
    assert t%2==0 and set(y)=={0,1} and sum(y)==t//2 and 0<=c<t
    return [a-b for a,b in zip(y,y[c:]+y[:c])]

def support(v):
    t=len(v)
    return max(sum(sorted((a-b for a,b in zip(v,v[-c:]+v[:-c])),reverse=True)[:t//2]) for c in range(t))

def bounds(t,k,eps,coef,proof):
    assert t%2==0 and eps[1]==eps[2]==0 and set(coef)<=set(eps)
    v=list(weights(t,k))
    pen=Q(0)
    for i,a in coef.items():
        pen+=eps[i]*abs(a)
        v=[p-a*r for p,r in zip(v,weights(t,i))]
    upper=support(v)/2+pen
    total=Q(0);d=[Q(0)]*t
    for word,c,p in proof:
        assert len(word)==t and set(word)=={'0','1'} and p>0
        total+=p
        d=[a+p*y for a,y in zip(d,delta(word,c))]
    assert total<=1 # leftover weight is the unchanged-word generator
    for i,e in eps.items():
        ver=abs(dot(d,weights(t,i)))
        assert (ver<2*e if e>0 else ver==0)
    lower=dot(d,weights(t,k))/2
    assert 0<=lower<=upper
    return lower,upper

def fit(t,k,eps):
    """Column generation over balanced words. The LP proposes a proof for bounds()."""
    import numpy as np
    from scipy.optimize import linprog
    assert eps[1]==eps[2]==0 and min(eps.values())==0 and t%2==0
    indices=sorted(set(eps)-{1})
    w=np.array(weights(t,k),float)
    A=np.array([weights(t,i) for i in indices],float)
    e=np.array([2*eps[i] for i in indices],float)
    idx=(np.arange(t)[None,:]-np.arange(t)[:,None])%t
    # Include a symmetric pair that can compensate for rounding of C.
    y='1'*(t//2)+'0'*(t//2)
    cols={(y,t//2):delta(y,t//2),(y[::-1],t//2):delta(y[::-1],t//2)}
    for count in range(150):
        D=np.array(list(cols.values()),float).T
        B=A@D
        lp=linprog(-(w@D),A_ub=np.vstack([B,-B,np.ones(D.shape[1])]),
            b_ub=np.r_[e,e,1],bounds=(0,None),method='highs-ds',
            options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if not lp.success:raise RuntimeError(lp.message)
        dual=-lp.ineqlin.marginals
        a=dual[:len(e)]-dual[len(e):-1]
        v=w-a@A
        dif=v[None,:]-v[idx]
        groups=np.argsort(-dif,axis=1)[:,:t//2]
        price=np.take_along_axis(dif,groups,axis=1).sum(1)
        if price.max()<=dual[-1]+3e-8:break
        for c in np.flatnonzero(price>dual[-1]+1e-8):
            word=np.zeros(t,dtype=int);word[groups[c]]=1
            s=''.join(map(str,word))
            cols[(s,int(c))]=delta(s,int(c))
    else:raise RuntimeError('column generation failed to converge')
    coef={i:Q(f'{v:.12f}') for i,v in zip(indices,a)}
    mass={key:Q(f'{p:.14f}') for key,p in zip(cols,lp.x) if p>0}
    def projection(i):
        return sum(p*dot(cols[key],weights(t,i)) for key,p in mass.items())
    h=projection(2)
    if h!=0:
        key=(y[::-1] if h>0 else y,t//2)
        mass[key]=mass.get(key,Q(0))-h/dot(cols[key],weights(t,2))
    assert projection(2)==0 and min(mass.values())>=0
    factor=max([sum(mass.values()),Q(1)]+[abs(projection(i))/(2*e) for i,e in eps.items() if e])
    factor=Q((10**13*factor).__ceil__()+1,10**13)
    proof=[(word,c,p/factor) for (word,c),p in mass.items() if p>0]
    lower,upper=bounds(t,k,eps,coef,proof)
    assert float(upper-lower)<3e-6,(float(lower),float(upper))
    return dict(t=t,k=k,tol={str(i):str(e) for i,e in eps.items()},coefficients={str(i):str(a) for i,a in coef.items()},
        proof=[[s,c,str(p)] for s,c,p in proof],iterations=count+1,lower=str(lower),upper=str(upper),
        lo=float(lower),hi=float(upper))

def box(t,k,eps):
    """Lower and upper certificates without pair reports, holding F1 exactly."""
    assert eps[1]==0 and all(v>0 for i,v in eps.items() if i!=1)
    import numpy as np
    from scipy.optimize import linprog
    # Normalize the feasibility test by the reporting bin half-width.
    idx=sorted(eps)
    scale=20000
    B=np.array([weights(t,i) for i in idx],float)*scale
    e=np.array([eps[i] for i in idx],float)*scale
    w=np.array(weights(t,k),float)
    lp=linprog(-w,A_ub=np.r_[B,-B],b_ub=np.r_[e,e],bounds=(-.5,.5),
        method='highs-ds',options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-9})
    if not lp.success:
        val,coef,z=numeric(t,k,eps)
    else:
        z=lp.x
        mu=-lp.ineqlin.marginals*scale
        coef={i:Q(f'{v:.14f}') for i,v in zip(idx,mu[:len(idx)]-mu[len(idx):])}

    zz=[Q(f'{u:.14f}') for u in z[:-1]];zz.append(-sum(zz))
    factor=max([Q(1),2*max(map(abs,zz))]+[abs(dot(weights(t,i),zz))/e for i,e in eps.items() if i!=1])
    factor=Q((10**13*factor).__ceil__()+1,10**13)
    z=[v/factor for v in zz]
    low=dot(weights(t,k),z);high=check(t,k,coef,eps)
    assert low<=high
    if float(high-low)>=3e-6:
        print("reported gap",t,k,float(low),float(high),flush=True)
    return dict(t=t,k=k,tol={str(i):str(e) for i,e in eps.items()},coefficients={str(i):str(a) for i,a in coef.items()},
       profile=list(map(str,z)),lower=str(low),upper=str(high),lo=float(low),hi=float(high))

def verify(path):
    data=json.loads(Path(path).read_text())
    for name,group in data['reports'].items():
        for mode,row in group.items():
            t=row['t'];k=row['k']
            assert t==data['t']
            eps={int(i):Q(v) for i,v in row['tol'].items()}
            coef={int(i):Q(v) for i,v in row['coefficients'].items()}
            if mode=='files':
                lo,hi=bounds(t,k,eps,coef,[(s,c,Q(p)) for s,c,p in row['proof']])
            else:
                assert mode=='box'
                z=list(map(Q,row['profile']))
                assert len(z)==t and sum(z)==0 and max(map(abs,z))<=Q(1,2)
                assert all(abs(dot(weights(t,i),z))<e if e else dot(weights(t,i),z)==0 for i,e in eps.items())
                lo=dot(weights(t,k),z);hi=check(t,k,coef,eps)
            assert str(lo)==row['lower'] and str(hi)==row['upper']
            assert float(lo)==row['lo'] and float(hi)==row['hi']
    return data

def main(t):
    root=Path('rank2/evidence/reporting')
    out=Path(os.environ['RANK_PRIVATE'])/f'rotation_risk_{t}.json'
    short=json.loads((root/f'short_{t}.json').read_text())
    cases={'powers':short['dyadic'][0],'anchors':short['endpoints'][0],
          'spaced':short['grid_free'][-1]}
    for n in (4,8,12,16):
        cases[f'prefix_{n}']=dict(inputs={str(i):0 for i in range(1,n+1)},worst_k=t)
    reports={}
    rec=dict(t=t,job=os.environ['SLURM_JOB_ID'],reports=reports)
    for name,case in cases.items():
        eps={int(k):Q(1,20000) for k in case['inputs']};eps[1]=Q(0)
        k=case['worst_k']
        a=box(t,k,eps)
        eps[2]=Q(0)
        b=fit(t,k,eps)
        reports[name]=dict(box=a,files=b)
        print(name,k,*[round(100*v,6) for v in [a['lo'],a['hi'],b['lo'],b['hi']]],b['iterations'],flush=True)
        out.write_text(json.dumps(rec,indent=2)+'\n')
        assert verify(out)==rec

if __name__=='__main__':
    for path in sys.argv[1:]:
        if path.endswith('.json'):verify(path)
        else:main(int(path))
