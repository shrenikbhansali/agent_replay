"""Every count and all modes in the 119 prescribed-sample reduction.
Exact rational inequalities, with both Chernoff and an improved second-
moment argument. No post-selection by the observed grade tables.
"""
from fractions import Fraction as F
import csv,math,sys
from pathlib import Path
from marks_certificate import quota_q
import stats_io as io

DATA=io.RES/'assist/inner119'
n,N=50000,25000
WIDTH=384
CONF=F(9,16)

def check(folder,b):
    kept={}
    for path in folder.glob(f'b{b}_*.csv'):
        with path.open()as f:
            for r in csv.DictReader(f):
                z,m,P,Q,o,c,D,R,d,L,t=map(int,r.values())
                assert z==b and 1<=m<=b and m not in kept and D>0 and R>o>=0
                assert c*R>=16*o*b*D and min(c,P,Q,d,L,t)>=0 and d<=Q
                q=F((Q+c)*b,2*D*(b-m))if b>m else F()
                hp=F(m*(P+c)-d,2*D*(m-1))if m>=2 else F()
                l=b-m
                if l>=2:
                    assert t*R*m*l>=o*D*b**3
                    hm=F(L+t,2*D)
                    if l>2*m:hm=min(hm,F(b**3,l*(l-1)*(l-2*m)))
                else:hm=F()
                assert min(q,hp,hm)>=0
                kept[m]=(q,hp,hm,F(o,R),F(c,2*D),F(t,2*D))
    assert sorted(kept)==list(range(1,b+1)),(b,len(kept))
    limits=[]
    for i,label in enumerate(['Q','H+','H-','discard','fee','toll']):
        m=max(kept,key=lambda k:kept[k][i])
        z=kept[m][i]
        print('max',b,label,m,z,float(z),flush=True)
        limits.append(dict(b=b,name=label,m=m,ratio=z,value=float(z)))
    return limits

def reference():
    minima=[(F(2),0)]*3
    for m in range(1,n+1):
        l=n-m
        q=quota_q(m)
        # Normalized lower bounds relative to (m/N) * centered energy.
        q0=1/(1+F(2*m,n*N))if m<n else F(2)
        hp=(m-q)/(m-1)if m>=2 else F(2)
        hm=(l-(1+F(l,N))*(m*q/l))/(l-1)if l>=2 else F(2)
        for i,v in enumerate((q0,hp,hm)):minima[i]=min(minima[i],(v,m))
    print('reference',[(float(x),m)for x,m in minima],flush=True)
    return minima

def regression(d,s,c):
    assert d>=1 and s>=d and 0<c<1
    # -log(c) series plus a geometric upper bound on its tail.
    a=1-c;M=28
    upper=sum(a**i/i for i in range(1,M+1))+a**(M+1)/(c*(M+1))
    power=F(s,d)*(a-c*upper)
    assert power>0
    inv=sum(power**i/math.factorial(i)for i in range(38))
    fail=d/inv
    assert 0<fail<1
    correction=1-F(2*(d-1),s)+(2*c+1)/(c*c)*F((d-1)**2+2*(d-1)*(s-1),s*s)
    rough=1/(c*c)
    eps=F(d,s)*min(correction,rough)/(1-fail)
    return fail,eps

def combine(b,L,s,d,c,ref):
    fail,eps=regression(d,s,c)
    # First-stage variance WD * R / [b*(R-1)]. Inner cross term
    # from selecting the same residual and same hit, at most
    # (W/b) L * R WD/[b*(R-1)] RSS. R>=b.
    price=max(L,(F(b,b-1)*(1+2*L/b)))
    overall=price*F(n,b)*(1+eps)/ref
    print('rank',d,'reject',float(fail),'epsilon',float(eps),'pay',float(price),'mse',float(overall),'root',math.sqrt(float(overall)))
    return dict(rank=d,s=s,b=b,inner=float(L),reference=float(ref),price=float(price),
                reject=float(fail),epsilon=float(eps),mse=float(overall),root=math.sqrt(float(overall)))

def main(folder=DATA):
    rows=[]
    for b in range(48848,48851):
        rows+=check(folder,b)
    ref=min(reference())[0]
    L=max(r['ratio']for r in rows)
    print('uniform upper',L,float(L),'reference lower',ref,float(ref))
    io.write(folder.relative_to(io.RES)/'cert.csv',rows)
    report=[combine(48848,L,WIDTH,d,CONF,ref)for d in range(1,8)]
    io.write(folder.relative_to(io.RES)/'fit.csv',report)
    # Simpler human-checkable rational enclosures where possible.
    for d in range(1,8):
        fail,eps=regression(d,WIDTH,CONF)
        assert fail<F(14,1000)and eps<F(219,10000)
    if L<F(1041,1000)and ref>F(9997,10000):
        direct=F(n,48848)*F(1041,1000)*F(10219,10000)/F(9997,10000)
        print('simple',direct,float(direct))
    print('targets',max(z['mse']for z in report))

if __name__=='__main__':main(*[Path(a)for a in sys.argv[1:]])
