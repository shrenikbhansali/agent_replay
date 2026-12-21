"""Independent, pure-Python integer certificate for note 88.

The C++ proof computes hypergeometric masses from mode recurrences. This
version bounds factorials with integer mantissas, computes individual cell
masses, and allows arbitrary omissions by explicitly pricing lost mass. No
floating point calculation is used to determine any inequality or count.
"""
import math,sys,csv,time
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/rounds/cert2'
n=50000
p=6250
W=2
N=25000
D=1<<36
Q=1<<64


def ceilratio(a,b):
    return -(-a//b)


def factorial_enclosure(B):
    """(low, high, exponent) encloses i! in units of 2^exponent."""
    lo=[1];hi=[1];e=[0]
    for i in range(1,n+1):
        a=i*lo[-1];b=i*hi[-1]
        k=max(b.bit_length()-B,0)
        lo.append(a>>k);hi.append(-(-b>>k));e.append(e[-1]+k)
    assert all(a<=b and (b-a)*2**62<=a for a,b in zip(lo,hi))
    return lo,hi,e


lo,hi,ex=factorial_enclosure(176)


def hg(t,m,s):
    """Return a lower bound on probability times Q, via falling factorials."""
    L=max(0,s+m-t);U=min(s,m)
    B=lo[m]*lo[t-m]*lo[s]*lo[t-s]
    A=hi[t]
    base=64+ex[m]+ex[t-m]+ex[s]+ex[t-s]-ex[t]
    def pt(c):
        assert L<=c<=U
        k=base-ex[c]-ex[m-c]-ex[s-c]-ex[t-m-s+c]
        val=B<<k if k>=0 else B>>-k
        if val==0:return 0
        return val//(A*hi[c]*hi[m-c]*hi[s-c]*hi[t-m-s+c])
    return pt


def bands():
    groups={}
    for i in range(p+1):
        if i>250:l=n-p
        else:
            l=next(1<<k for k in range(16) if (1<<(4*k))*p**3 >= (2*n)**4*(2*i+1)**3)
        groups.setdefault(l,[]).append(i)
    for l,group in groups.items():
        assert group==list(range(group[0],group[-1]+1))
        yield l,group[0],group[-1]


def decision(l,c):
    if l==n-p:
        q=min(p,2*c)
        return ceilratio(N*q,p+q)
    return min(l//4,c+1+c*l//(n-l)+math.isqrt(N*l*l*c)//(8*n))


def prepare():
    OUT.mkdir(exist_ok=True)
    # Validate factorial ratios against integer combinatorics on smaller tables.
    for t in range(1,41):
        for a in range(t+1):
            for b in range(t+1):
                q=hg(t,a,b)
                for c in range(max(0,a+b-t),min(a,b)+1):
                    want=math.comb(a,c)*math.comb(t-a,b-c)*Q//math.comb(t,b)
                    assert q(c)==want
    with (OUT/'conditional.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['l','c','mass','cap'])
        for l,a,b in bands():
            seen=[]
            for c in range(a,n-l-p+b+1):
                if l==n-p:weight=Q
                else:
                    q=hg(n-l,c,p)
                    weight=sum(q(i) for i in range(max(a,c+p+l-n),min(c,b)+1))
                if weight:
                    assert 0<weight<=Q
                    j=decision(l,c)
                    assert 1<=j and l<=3*(l-2*j)
                    w.writerow([l,c,weight,j])
                    seen.append(c)
            print(l,a,b,min(seen),max(seen),flush=True)


def conditional():
    rules={}
    with (OUT/'conditional.csv').open() as f:
        for r in csv.DictReader(f):
            l,c,weight,j=(int(r[k]) for k in ['l','c','mass','cap'])
            rules.setdefault(l,{})[c]=(weight,j)
    for l,terms in rules.items():yield l,min(terms),max(terms),terms


def prove(m,schedule):
    P=R=accounted=0
    den=m*m
    for l,start,end,subset in schedule:
        s0=n-l
        # Any omitted mass is paid for, so no probabilistic tail bound
        # or Gaussian approximation is needed here.
        half=24+12*math.isqrt(m*(n-m)*s0*l//(n*n*(n-1)))
        mean=m*s0//n
        first=max(start,m-l,mean-half)
        last=min(end,m,s0,mean+half)
        if last<first:continue
        q=hg(n,m,s0)
        for c in range(first,last+1):
            v=q(c)
            if not v or c not in subset:continue
            weight,j=subset[c]
            pr=v*weight//Q
            if not pr:continue
            accounted+=pr
            h=W*j
            s=l-h
            z=m-c
            # Upper bound E[(C-j)+] in units of 1/(2l).
            delta=l*(c-j)+s*z
            var=s*h*z
            square=delta*delta+4*var
            root=math.isqrt(square)
            e=min(2*l*max(0,m-j),delta+root+int(root*root!=square))
            # Upper bound E[(C-j)+ a] in units of 1/(2l^2).
            b=min(2*var+e*s*z,e*l*z)
            assert b>=0 and e>=0
            # Combine into two fractions before rounding, distinct from C++.
            a1=2*j*l*h*z*s+e*c*s*s+b*l
            a2=2*j*l*l*h*z*s*(l-z)+b*h*h*(l-1)
            div=den*2*j*l*s*s
            P+=pr*ceilratio(N*D*a1,div)
            R+=pr*ceilratio(N*D*a2,div*l*(l-1))
    gap=Q-accounted
    assert 0<=gap<Q
    # Add an equal amount to the bound at every t, not the coefficients.
    fee=ceilratio(gap*9*N*D,Q)
    a=ceilratio(P,Q);b=ceilratio(R,Q)
    def at(t):
        if m==1:return t*b
        return ceilratio(a*t*(m-t)+b*t*(t-1),m*(m-1))
    cand=[0,m]
    if a>b:
        j=(a*m-b)//(2*(a-b))
        cand.extend([max(0,min(m,v)) for v in (j,j+1)])
    value,target=max((at(t),t) for t in cand)
    return (m,target,a,b,gap,fee,value+fee,D,Q)


def run(first,last):
    start=time.monotonic()
    schedule=list(conditional())
    peak=(0,0,0)
    with (OUT/f'proof_{first}_{last}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['m','t','P','Q','omitted','penalty','upper','denominator','probability_scale'])
        for m in range(first,last+1):
            item=prove(m,schedule)
            w.writerow(item)
            peak=max(peak,(item[6],m,item[1]))
            if m%2500==0:print(m,peak,'s',round(time.monotonic()-start),flush=True)
    print('independent',peak,D,'max under 1.43',100*peak[0]<143*D)


def read(path):
    with path.open() as f:
        for r in csv.DictReader(f):
            yield {k:int(v) for k,v in r.items()}


def verify():
    other=OUT.parent/'cert1'
    assert list(bands())==[(v['L'],v['first'],v['last']) for v in read(other/'bands.csv')]
    rows=sorted((r for f in OUT.glob('proof_*_*.csv') for r in read(f)),key=lambda r:r['m'])
    assert [r['m'] for r in rows]==list(range(1,n+1))
    worst=max(rows,key=lambda r:r['upper'])
    top=F(worst['upper'],D)
    err=F(0)
    for a,b in zip(rows,read(other/'certificate.csv'),strict=True):
        m=a['m']
        assert m==b['m'] and a['denominator']==D
        for k in ('P','Q'):
            err=max(err,abs(F(a[k],D)-F(b[k],b['denominator'])))
        assert a['upper']/D<=b['upper']/b['denominator']+3.e-7
        # Verify the C++ integer maximization independently from its rows.
        c,d=b['P'],b['Q']
        if m==1:best=d
        else:
            test=[0,m]
            if c>d:
                i=(m*c-d)//(2*(c-d))
                test.extend(max(0,min(m,v)) for v in (i,i+1))
            best=max(ceilratio(c*t*(m-t)+d*t*(t-1),m*(m-1)) for t in test)
        assert best+b['penalty']==b['upper']
    print('max independent PMF coefficient difference',float(err))
    print('worst',worst,'fraction',top,float(top))
    assert top<F(143,100)
    with (OUT/'verified.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='check':verify()
    else:run(*map(int,sys.argv[1:]))
