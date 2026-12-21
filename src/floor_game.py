"""Three-round lower bounds with positive tolerance on all tables (note 108).

  python3 src/floor_game.py search  # needs SciPy, creates weights once
  python3 src/floor_game.py verify  # exact certificate, standard library

Weights can be arbitrary. The proof only uses exact rational arithmetic
to check a supporting line for each integer knot of residual cost.
"""
import json,sys,csv
from fractions import Fraction as F
from pathlib import Path
from envelope import n,W,N,a,B,D,scales,family

BASE=Path(__file__).resolve().parents[1]/'results/floor'
TAU=[F(0),F(1,20),F(1,10),F(1,4),F(1,2),F(3,4),F(1)]


def coefficient(t,r):
    d=F(N,N-1)
    assert 0<r and a*r<=1 and 0<=t<=1
    if not t:return r/d
    assert a*r<1
    return r/(d+t*t*(r/(1-r)+r*B/((1-a*r)*N)))


def best(t):
    if not t:return 1/a
    den=2048
    return max((F(i,den)/a for i in range(1,den)),key=lambda r:coefficient(t,r))


def factors(t,r):
    ref=scales('quota')
    assert ref[0]>=1 and min(ref[2:])>=1 and ref[0]>=4*t*t/n
    return [F(1),a*ref[1]*coefficient(t,r)]+[1/(1+t)**2]*(B-1)


def discover(t):
    import numpy as np
    from scipy.optimize import linprog
    r=best(t)
    mult=np.array([float(x) for x in factors(t,r)])
    xx=np.linspace(0,1,2001)
    norm=np.array(list(map(float,scales('quota'))))
    def one(alpha):
        c=2*alpha+1
        blocks=[]
        dense=(2*alpha/c)**2/(xx+c/N)-1/W
        for u in range(B+1):
            g=[dense,np.full_like(xx,float(u/a))]
            for m in range(2,B+1):
                z=np.maximum(xx-(2*W*m+m-1)/n,0)
                g.append((N*max(0,m-u)/m**2)*z**m)
            blocks.append(np.c_[-np.stack(g,axis=1)*mult/norm,np.ones_like(xx)])
        A=np.concatenate(blocks)
        f=linprog(np.r_[np.zeros(len(norm)),-1],A_ub=A,b_ub=np.zeros(len(A)),
          A_eq=np.c_[np.ones((1,len(norm))),0],b_eq=[1.],method='highs')
        assert f.success
        return -f.fun,alpha,f.x[:-1]
    peak,alpha,w=max((one(j) for j in [48,64,80,96,112]),key=lambda v:v[0])
    vals=[max(0,int(round(float(x)*D))) for x in w]
    vals[vals.index(max(vals))]+=D-sum(vals)
    print('search',t,peak,r,vals)
    return dict(numerators=vals,alpha=alpha,r=str(r))


def certify(t,rule):
    r=F(rule['r'])
    alpha=rule['alpha']
    assert isinstance(alpha,int) and alpha>0
    vals=rule['numerators']
    assert all(type(x)==int for x in vals)
    assert len(vals)==B+1 and min(vals)>=0 and sum(vals)==D
    w=[F(p,D)*k for p,k in zip(vals,factors(t,r))]
    dot=lambda v:sum(x*y for x,y in zip(v,w))
    records=[]
    for u in range(B+1):
        l,h=F(0),F(1)
        for _ in range(40):
            mid=(l+h)/2
            v,d=family(mid,u,'quota',alpha)
            if dot(d)<0:l=mid
            else:h=mid
        # For x in [0,1], the tangent is bounded below by its smaller
        # endpoint. No assumption on the quality of the LP or root.
        value=dot(v);slope=dot(d)
        bound=value+min(-mid*slope,(1-mid)*slope)
        records.append(dict(tau=t,u=u,alpha=alpha,x0=mid,value=value,slope=slope,lower=bound))
    worst=min(x['lower'] for x in records)
    print('certified',t,float(worst),'r',r,'coefficient',float(coefficient(t,r)))
    return dict(tau=t,r=r,alpha=alpha,one=coefficient(t,r),lower=worst,decimal=float(worst)),records


def store(tag,rows):
    path=BASE/(tag+'.csv')
    if path.exists():
        with path.open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]
    else:
        with path.open('x',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)


def main(mode):
    BASE.mkdir(exist_ok=True)
    path=BASE/'weights.json'
    if mode=='search':
        weights={str(t):discover(t) for t in TAU}
        with path.open('x') as f:json.dump(weights,f,indent=1,sort_keys=True)
    else:assert mode=='verify'
    saved=json.loads(path.read_text())
    summary=[];cuts=[]
    for t in TAU:
        rec,v=certify(t,saved[str(t)])
        summary.append(rec);cuts+=v
    store('summary',summary);store('cuts',cuts)


if __name__=='__main__':main(sys.argv[1])
