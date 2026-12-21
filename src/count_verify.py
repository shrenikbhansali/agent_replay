"""Integer maximization of each certified numerator on either side of a count floor."""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import csv,sys

OUT=Path(__file__).resolve().parents[1]/'results/absolute'
n=50000;N=n//2

def interval(m,q,h,delta=F(1)):
    # Maximize min( (q t²+h t(m−t))/(D N δ²),
    #                (q t+h(m−t)) (nN+2m)/(D N m(n−t)) )
    # The second function is monotone. Include adjacent integers at
    # each boundary and at the vertex of the first, if concave.
    test={0,1,m}
    def around(t):
        for z in (t-1,t,t+1):
            if 0<=z<=m:test.add(z)
    if h>q:around(m*h//(2*(h-q)))
    a,b=delta.numerator**2,delta.denominator**2
    d=(m*n*b)**2-4*m*b*a*(n*N+2*m)
    if d>=0:
        k=isqrt(d)
        around((m*n*b-k)//(2*m*b));around((m*n*b+k)//(2*m*b))
    return test

def value(m,t,q,h,D,delta=F(1)):
    a=t*(t*q+(m-t)*h)
    b=m*t*(n-t)
    c=n*N+2*m
    if delta.numerator**2*c>=b*delta.denominator**2:
        return F(a*delta.denominator**2,D*N*delta.numerator**2)
    return F(a*c,D*N*b)

def read(tag,folder=OUT):
    vals={}
    for f in folder.glob(f'{tag}_*.csv'):
        if not f.stem.split('_')[-1].isdigit():continue
        with f.open()as g:
            for r in csv.DictReader(g):
                m=int(r['m'])
                assert m not in vals
                vals[m]=tuple(int(r[k])for k in ['Q','H','omitted'])
    assert set(vals)==set(range(1,n+1)),len(vals)
    assert vals[n][0]==vals[1][1]==0
    return vals

def maximize(tag,delta=F(1),folder=OUT):
    v=read(tag,folder)
    D=1<<(35 if tag=='proof'else 36)
    missden=1<<(57 if tag=='proof'else 64)
    largest=max(r[2]for r in v.values())
    best=(F(),0,0)
    rows=[]
    for m,(q,h,miss) in sorted(v.items()):
        assert 0<=miss<missden and min(q,h)>=0
        peak,t=max((value(m,u,q,h,D,delta),u)for u in interval(m,q,h,delta))
        best=max(best,(peak,m,t))
        rows.append(dict(m=m,t=t,ratio=peak))
    a,b=delta.numerator,delta.denominator
    with (folder/f'{tag}_delta{a}over{b}.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    x,m,t=best
    print(tag,'floor',delta,'m',m,'t',t,'max',x,float(x),float(x)**.5,
          'max omitted',largest,'/',missden,flush=True)
    return best

if __name__=='__main__':
    folder=Path(sys.argv[3])if len(sys.argv)>3 else OUT
    for k in sys.argv[1].split(','):
        for d in sys.argv[2].split(','):
            p,m,t=maximize(k,F(d),folder)
            if folder==OUT and d=='1':assert p<F(6,5)

