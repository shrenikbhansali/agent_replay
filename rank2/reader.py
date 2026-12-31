"""Conditional accuracy intervals from public tables. The verifier needs only Python."""
from fractions import Fraction as Q
from functools import lru_cache
from rank2.short_table import weights
import math

def require(condition, detail):
    if not condition:
        raise ValueError(detail)

def cells(table,j):
    t=table['t'];budgets=table['indices'];display=table['display'][j]
    require(t>=2 and len(set(budgets))==len(budgets)==len(display)>0, "table dimensions")
    require(2<=min(budgets)<=max(budgets)<=t, "budget range")
    require(all(type(x)==int and 0<=x<=10000 for x in display), "printed percentage")
    mean=Q(table['f1'])
    require(0<=mean<=1, "mean")
    return {1:(mean,mean),**{k:(max(Q(0),Q(2*y-1,20000)),min(Q(1),Q(2*y+1,20000))) for k,y in zip(budgets,display)}}

def dual(t,k,span,sign,coef):
    """Outward upper bound on sign*F_k from a rational dual certificate."""
    require(sign in (1,-1) and set(coef)<=set(span), "coefficient labels")
    r=[sign*v for v in weights(t,k)]
    value=Q(0)
    for index,a in coef.items():
        y=span[index]
        value+=a*y[int(a>=0)]
        r=[v-a*w for v,w in zip(r,weights(t,index))]
    return value+sum(max(Q(0),v) for v in r)

@lru_cache(None)
def basis(t,ks):
    import numpy as np
    B=np.array([weights(t,k) for k in ks],float)
    return np.vstack([B,-B])

def fit(t,k,span,sign):
    import numpy as np
    from scipy.optimize import linprog
    keys=tuple(span)
    W=basis(t,keys)
    lo,hi=map(np.array,zip(*span.values()))
    # Normalize the feasibility unit for numerical proposal only.
    rhs=np.r_[hi,-lo].astype(float)
    w=np.array(weights(t,k),float)
    for factor,method in [(100.,'highs-ds'),(1000.,'highs-ipm'),(1.,'highs')]:
        z=linprog(-sign*w,A_ub=factor*W,b_ub=factor*rhs,bounds=(0.,1.),method=method,
            options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if z.success:break
    if not z.success:raise ValueError(z.message)
    m=-factor*z.ineqlin.marginals
    coefs={k:Q(f'{a:.12f}') for k,a in zip(keys,m[:len(keys)]-m[len(keys):]) if abs(a)>1e-12}
    alternatives=[coefs,{}]
    if k in span:alternatives.append({k:Q(sign)})
    best=min(alternatives,key=lambda c:dual(t,k,span,sign,c))
    val=dual(t,k,span,sign,best)
    if abs(float(val)+z.fun)>5e-7:raise ArithmeticError((k,val,z.fun))
    return dict(bound=str(sign*val),coef={str(k):str(a) for k,a in best.items()})

def interval(table):
    """Run once per disclosed table. The proof can be replayed without SciPy."""
    t=table['t']
    result=[]
    for j in range(len(table['models'])):
        s=cells(table,j)
        result.append([[fit(t,k,s,sign) for sign in [-1,1]] for k in range(2,t+1)])
    return result

def verify(table,proof):
    """Check bounds conditional on valid inputs. Use table_audit for feasibility."""
    t=table['t'];j=len(table['models'])
    require(j==len(proof)==len(table['display'])>=2 and len(set(table['models']))==j, "model roster")
    intervals=[]
    for a,p in enumerate(proof):
        require(len(p)==t-1, "number of budgets")
        s=cells(table,a);r=[]
        for k,row in enumerate(p,2):
            require(len(row)==2, "number of endpoints")
            l,h=[Q(q['bound']) for q in row]
            require(0<=l<=h<=1, "bounds")
            for z,sign in zip(row,[-1,1]):
                c={int(i):Q(v) for i,v in z['coef'].items()}
                require(sign*dual(t,k,s,sign,c)==Q(z['bound']), "dual coefficient check")
            r.append((l,h))
        intervals.append(r)
    return intervals

def recommendation(v,names):
    """The deterministic minimax rule for independent interval uncertainty."""
    def cost(i):
        return max(Q(0),max(y[1] for j,y in enumerate(v) if j!=i)-v[i][0])
    a=min(range(len(v)),key=lambda i:(cost(i),names[i]))
    u=max(y[1] for j,y in enumerate(v) if j!=a)
    return dict(choice=a,worst=str(cost(a)),strict=bool(v[a][0]>u))

def interpolate(table,log):
    def x(q):return math.log(q) if log else Q(q)
    result=[]
    for row in table['display']:
        points={1:Q(table['f1']),**{k:Q(y,10000) for k,y in zip(table['indices'],row)}}
        series=[]
        for k in range(2,table['t']+1):
            a=max(z for z in points if z<=k)
            if a==k or k>max(points):s=points[a]
            else:
                b=min(z for z in points if z>k)
                s=points[a]+(points[b]-points[a])*(x(k)-x(a))/(x(b)-x(a))
            series.append(float(s))
        result.append(series)
    return result

def decisions(table,proof):
    intervals=verify(table,proof)
    names=table['models']
    act=[recommendation(r,names) for r in zip(*intervals)]
    mid=[[float((l+h)/2) for l,h in q] for q in intervals]
    def choose(scores):
        return [min(range(len(col)),key=lambda j:(-col[j],names[j])) for col in zip(*scores)]
    def values(log):
        v=interpolate(table,log)
        return dict(choices=choose(v),estimates=v)
    shown=table['display']
    pairs=[]
    for a in range(len(names)):
        for b in range(a+1,len(names)):
            pairs.append(dict(a=a,b=b,signs=[int(x>y)-int(x<y) for x,y in zip(shown[a],shown[b])]))
    top=[i for i,v in enumerate(shown) if v==list(map(max,zip(*shown)))]
    top.sort(key=lambda j:names[j])
    two=min(range(len(names)),key=lambda a:(-shown[a][table['indices'].index(2)],names[a]))
    return dict(chosen=act,midpoint=mid,linear=values(False),log=values(True),common=top,pairs=pairs,two=two,
                counts={str(c):sum(Q(r['worst'])<=c for r in act) for c in (Q(0),Q(1,1000),Q(1,200),Q(1,100))})
