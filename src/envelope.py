"""Pointwise risk relative to the sequential sum-quota estimator, note 104.

Sharp finite lower certificate at n=50000 and upper via 91 coefficient
brackets. The small LP finds weights only. The verifier uses integers and
fractions, dyadic tangents on [0,1], all integer knots of a piecewise-linear
objective, and upper bounds on discarded mass from the earlier certificate.
No actual scores or simulation.
"""
from pathlib import Path
from fractions import Fraction as F
import math,csv,sys,json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/envelope'
SRC=ROOT/'results/insertion/proof91/certificate.csv'
n=50000;W=2;N=n//W
a=F(1)+F(1,W)
M=math.isqrt(N)
k0=n//(W+1)
A=F(k0,k0-1)
B=12
ALPHA=48
D=10**8


def limits():
    # Uniform upper factors relative to m²/N (P) or m²(1−x)/N (Q).
    e=F(M,N)
    q0=A*(1+e/(1-e)**3)/(1-A/N)
    p0=1+q0/N+e/(1-e)**2
    q1=A*N*(1+F(1,M))/(N-1-A)
    p1=(1+F(1,M)+q1/N)*N/(N-1)
    vals=(q0,p0,q1,p1)
    return dict(zip(['small_Q','small_P','large_Q','large_P'],vals))


def pcap(m):
    # Bound for E_quota(m,t=1) in units of m/N, at small m.
    assert 1<=m<=B
    e=F(m,N);x=F(m,n)
    q=A*(1+e/(1-e)**3)/(1-A/N)
    return q*(1-x) if m==1 else 1+q/N+e/(1-e)**2


def scales(goal):
    if goal=='quota':
        dense=F(N*(n-k0),k0*(n-1))
        return [dense,pcap(1)]+[pcap(m) for m in range(2,B+1)]
    if goal=='scale':
        return [F(1)]+[F(n-1,n)]*B
    raise ValueError


def family(x,u,goal,alpha=ALPHA):
    # Lower bounds for a deterministic seed, averaged individually over
    # adversarial alternatives on the original randomized acquisition.
    norm=scales(goal)
    val=[(F(2*alpha,2*alpha+1)**2/(x+F(2*alpha+1,N))-F(1,W)),F(u)/a]
    der=[-F(2*alpha,2*alpha+1)**2/(x+F(2*alpha+1,N))**2,0]
    for m in range(2,B+1):
        xp=max(0,x-F(2*W*m+m-1,n))
        q=F(N*max(m-u,0),m*m)
        val.append(q*xp**m)
        der.append(q*m*xp**(m-1))
    return [v/b for v,b in zip(val,norm)],[v/b for v,b in zip(der,norm)]


def find(goal):
    import numpy as np
    from scipy.optimize import linprog
    xx=np.linspace(0,1,1601)
    s=np.array(list(map(float,scales(goal))))
    def relax(alpha):
        den=2*alpha+1
        dense=(2*alpha/den)**2/(xx+den/N)-1/W
        blocks=[]
        for u in range(B+1):
            columns=[dense,np.full_like(xx,float(u/a))]
            for m in range(2,B+1):
                d=(2*W*m+m-1)/n
                columns.append((N*max(m-u,0)/m**2)*np.maximum(0,xx-d)**m)
            z=np.stack(columns,axis=1)/s
            blocks.append(np.c_[-z,np.ones_like(xx)])
        c=np.r_[np.zeros(len(s)),-1]
        mat=np.concatenate(blocks)
        f=linprog(c,A_ub=mat,b_ub=np.zeros(len(mat)),A_eq=np.c_[np.ones((1,len(s))),0.],
                    b_eq=[1.],method='highs')
        assert f.success
        return -f.fun,alpha,f.x[:-1]
    results=[relax(q) for q in [32,48,56,64,72,80,100]]
    v,alpha,w=max(results,key=lambda r:r[0])
    print(goal,v,alpha,w)
    phi=[max(0,int(round(float(k)*D))) for k in w]
    phi[phi.index(max(phi))]+=D-sum(phi)
    return dict(alpha=alpha,numerators=phi)


def check(goal,record):
    weights=[F(v,D) for v in record['numerators']]
    assert len(weights)==B+1 and sum(weights)==1 and min(weights)>=0
    alpha=record['alpha']
    assert type(alpha)==int and alpha>0 and weights[0]>0 and weights[1]>0
    def dot(z):return sum(p*q for p,q in zip(weights,z))
    vals=[]
    for u in range(B+1):
        lo,hi=F(0),F(1)
        for _ in range(36):
            mid=(lo+hi)/2
            if dot(family(mid,u,goal,alpha)[1])<0:lo=mid
            else:hi=mid
        v,d=family(mid,u,goal,alpha)
        # Tangent at this point is a global lower bound for the convex
        # function. No accuracy of the root search is assumed.
        t=dot(v);s=dot(d)
        low=t+min(-s*mid,s*(1-mid))
        vals.append(dict(goal=goal,alpha=alpha,u=u,center=mid,at=t,slope=s,lower=low,value=float(low)))
    best=min(r['lower'] for r in vals)
    print(goal,'certified',float(best),[(v['u'],round(v['value'],5)) for v in vals])
    return best,vals


def upper():
    rows=[]
    with SRC.open() as f:
        for m,r in enumerate(csv.DictReader(f),1):
            assert m==int(r['m'])
            den=int(r['denominator']);fee=int(r['fee'])
            assert fee*int(r['probability_scale'])>=16*N*den*int(r['omitted'])
            p=F(int(r['P'])+fee,den)
            q=F(int(r['Q'])+fee,den)
            # P and Q are in units m^2/N. For q the t=n=m case
            # has zero error by construction and is handled analytically.
            qp=p if m>1 else F(0)
            qq=q*F(n*N+2*m,N*(n-m)) if m<n else F(0)
            # For S, only t=1 and t=m need checking since after division
            # by t the difference of risks is affine. t=m=n is exact.
            sp=p*F(n,n-1) if m>1 else F(0)
            sq=q*F(n,n-m) if m<n else F(0)
            rows.append(dict(m=m,quota_P=qp,quota_Q=qq,scale_P=sp,scale_Q=sq))
    assert len(rows)==n
    for tag in ('quota_P','quota_Q','scale_P','scale_Q'):
        v,m=max((q[tag],q['m']) for q in rows)
        print(tag,m,v,float(v))
    return rows


def store(name,rows):
    p=OUT/(name+'.csv')
    if p.exists():
        with p.open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]
    else:
        with p.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)


def main(command):
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'weights.json'
    if command=='search':
        found={goal:find(goal) for goal in ['quota','scale']}
        with path.open('x') as f:json.dump(found,f,indent=1,sort_keys=True)
    else:assert command=='verify'
    with path.open() as f:values=json.load(f)
    for k,v in limits().items():print('quota',k,float(v),v)
    rows=upper()
    record=[];tangents=[]
    for goal in ['quota','scale']:
        low,cuts=check(goal,values[goal]);tangents.extend(cuts)
        high=max(max(t[goal+'_P'],t[goal+'_Q']) for t in rows)
        record.append(dict(goal=goal,lower3=low,upper4=high,min3=float(low),max4=float(high),ratio=low/high,
                    ratio_rmse=math.sqrt(low/high)))
    store('summary',record);store('tangents',tangents);store('upper',rows)
    print('ratios',[(v['goal'],v['min3'],v['max4'],v['ratio_rmse']) for v in record])


if __name__=='__main__':main(sys.argv[1])

