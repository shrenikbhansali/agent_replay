"""Integer proof for the four-round insertion estimator on every 50k table.

The only non-stdlib dependency is panel_independent.py (also stdlib).
Use Python integers. All discarded probability is charged to the bound.
The proof uses the exact E[(q-m)^2] kernel, plus an upper bound for E[q²/j]-m.
No empirical counts or random numbers. See notes 90 and 91.

  python3 src/insert_certificate.py 91 prepare
  python3 src/insert_certificate.py 91 block 1 50000
  python3 src/insert_certificate.py 91 join

Split 'block' into contiguous non-overlapping integer intervals for speed.
Pass 88 for the earlier schedule with the insertion estimator.
"""
import csv,math,sys,time
from pathlib import Path
import panel_independent as base

n=50000
N=25000
W=2
F=1<<64
D=1<<36
assert (n,N,W,F)==(base.n,base.N,base.W,base.Q)
OUT=Path(__file__).resolve().parents[1]/'results/insertion'
GROUPS={91:[(256,0,0),(512,1,8),(1024,9,24),(2048,25,58),(4096,59,131),(8192,132,298),
            (16384,299,753),(32768,754,2963),(35000,2964,3125)],
        88:list(base.bands())}
PILOT={88:6250,91:3125}


def ceil(a,b):
    return -(-a//b)


def ceilroot(x):
    y=math.isqrt(x)
    return y+(y*y<x)


def length(H):
    d=3125+2*(H+8)
    r=ceil(100000*(H+8),d)
    return min(35000,1<<(r-1).bit_length())


def capacity(rule,L,c):
    if rule==88:return base.decision(L,c)
    if rule!=91:raise ValueError
    return min((L-1)//2,1+(50000*c)//(50000-L+2*c))


def domain(a,m,k,restrict_first,restrict_last):
    """A finite range, possibly empty. Validity never relies on tail shape."""
    center=k*m//a
    width=36+12*math.isqrt(k*m*(a-k)*(a-m)//(a*a*(a-1)))
    x=max(restrict_first,center-width,k+m-a,0)
    y=min(restrict_last,center+width,k,m)
    return range(x,y+1)


def prepare(rule):
    start=time.monotonic()
    p=PILOT[rule];R=n-p
    out=OUT/('proof'+str(rule))
    out.mkdir(exist_ok=True)
    found=[]
    with (out/'conditional.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['L','c','A','B','E','J','Jm'])
        for L,first,last in GROUPS[rule]:
            if rule==91:
                assert all(length(i)==L for i in range(first,last+1))
            found.extend(range(first,last+1))
            assert W<L<=R
            seen=0
            for c in range(first,n-L-p+last+1):
                J=capacity(rule,L,c)
                Jm=capacity(rule,L,c-1) if c>first and L!=R else J
                assert 1<=Jm<=J and 2*J<L
                assert R<=4*(R-2*J)
                positions=domain(n-L,c,p,first,last)
                if not positions:continue
                mass=base.hg(n-L,c,p)
                A=B=E=0
                for H in positions:
                    v=mass(H)
                    b=c-H
                    A+=v;B+=b*v;E+=b*b*v
                assert 0<=A<=F and B*B<=A*E
                if A:
                    w.writerow((L,c,A,B,E,J,Jm))
                    seen+=1
            print(rule,L,first,last,seen,round(time.monotonic()-start,2),flush=True)
    assert found==list(range(p+1))


def data(rule):
    bands={}
    out=OUT/('proof'+str(rule))
    with (out/'conditional.csv').open() as f:
        for row in csv.DictReader(f):
            l,c,a,b,e,j,jm=map(int,row.values())
            bands.setdefault(l,{})[c]=(a,b,e,j,jm)
    assert list(bands)==[v[0] for v in GROUPS[rule]]
    return [(l,min(rows),max(rows),rows) for l,rows in bands.items()]


def gram(A,B,E,x,y):
    return x*(x*A+2*y*B)+y*y*E


def kernel(R,m,L,c,A,B,E,J,Jm):
    """A=sum weight, B=sum b weight, E=sum b² weight over pilot counts.

    At fixed c,L the hit count a in the late wave is independent of b.
    q-m = [x + y b] / d + (a-Ea) [u+v b]/(k*k0*s).
    x,y,u,v below are integer coefficients. This decomposes the conditional
    second moment without subtracting two large approximate real numbers.
    """
    z=m-c
    h=W*J;hm=W*Jm
    k=R-h;k0=R-hm
    s=L-h
    assert 0<=z<=L and 0<s<=L and 0<k<=k0
    d=k*k0*L
    v=R*(h-hm)
    x=-z*d+z*s*R*k0
    y=hm*k*L+v*z
    u=R*k0*s
    V=z*h*(L-z)
    q1=gram(A,B,E,x,y)
    q2=gram(A,B,E,u,v)
    qtop=(L-1)*s*q1+V*q2
    qbottom=A*d*d*(L-1)*s
    assert min(q1,q2)>=0
    # E[C(C-J)_+] <= min(m E[(C-J)+], E C E[(C-J)+] + Var C).
    # e bounds 2L E[(C-J)+], moment bounds 2L² E[C(C-J)_+].
    moment=0
    if J<m:
        Y=c*L+z*s
        diff=Y-J*L
        vv=ceil(V*s,L-1)
        e=2*diff if J<=c else min(2*L*(m-J),diff+ceilroot(diff**2+vv))
        moment=min(m*L*e,Y*e+2*vv)
        assert moment>=0
    # P <= E[(w-1)q + w² C(C-J)+ /J], w=R/k.
    mean=(m*d+x)*A+y*B
    p1=h*mean;p2=R*R*moment
    p1d=k*A*d;p2d=2*k*k*L*L*J
    ptop=p1*p2d+p2*p1d
    pbottom=p1d*p2d
    assert 0<=mean<=4*m*d*A and ptop>=0
    return ceil(D*N*ptop,m*m*pbottom),ceil(D*N*qtop,m*m*qbottom)


def prove(rule,m,bands):
    R=n-PILOT[rule]
    mass=U=V=0
    # Retained product measure. Rounding down loses probability, never
    # adds any. Each kernel is nonnegative and rounded up.
    for L,lo,hi,rows in bands:
        cases=domain(n,m,n-L,lo,hi)
        if not cases:continue
        hg=base.hg(n,m,n-L)
        for c in cases:
            if c not in rows:continue
            A,B,E,J,Jm=rows[c]
            pr=hg(c)*A//F
            if pr==0:continue
            P,Q=kernel(R,m,L,c,A,B,E,J,Jm)
            U+=P*pr;V+=Q*pr;mass+=pr
    gap=F-mass
    assert 0<=gap<F
    # Each actual estimate and truth lie in [0,4m]. The P integrand
    # q²/j-q and the Q integrand (q-m)² are at most 16m². Coefficients
    # are nonnegative and sum to t/m <=1. Charge the discarded mass.
    fee=ceil(gap*(16*N*D),F)
    P=ceil(U,F);Q=ceil(V,F)
    def loss(t):
        if m==1:return t*Q
        return ceil(t*((m-t)*P+(t-1)*Q),m*(m-1))
    test=[0,m]
    if P>Q:
        a=(m*P-Q)//(2*(P-Q))
        test.extend([max(0,min(m,j)) for j in (a,a+1)])
    val,t=max((loss(j),j) for j in test)
    return (m,t,P,Q,gap,fee,val+fee,D,F)


def block(rule,i,j):
    assert 1<=i<=j<=n
    path=OUT/f'proof{rule}/proof_{i}_{j}.csv'
    start=time.monotonic()
    schedule=data(rule)
    peak=0
    with path.open('x',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['m','t','P','Q','omitted','fee','upper','denominator','probability_scale'])
        for m in range(i,j+1):
            a=prove(rule,m,schedule)
            peak=max(peak,a[6])
            wr.writerow(a)
            if m%1000==0:
                print('checked',rule,m,'peak',peak,D,'time',round(time.monotonic()-start,2),flush=True)
    print('bound',i,j,peak,D)


def join(rule):
    out=OUT/f'proof{rule}'
    table=[]
    for path in out.glob('proof_*_*.csv'):
        with path.open() as f:
            table.extend(dict((k,int(v)) for k,v in r.items()) for r in csv.DictReader(f))
    table.sort(key=lambda x:x['m'])
    assert [row['m'] for row in table]==list(range(1,n+1))
    peak=max(table,key=lambda x:x['upper'])
    assert peak['denominator']==D and all(v['denominator']==D and v['probability_scale']==F for v in table)
    print('maximum',peak,'decimal',peak['upper']/D,'largest missing fraction',max(v['omitted'] for v in table)/F)
    with (out/'certificate.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0].keys())
        w.writeheader();w.writerows(table)
    if rule==91:assert peak['upper']*1000<1001*D
    if rule==88:assert peak['upper']*4<5*D


if __name__=='__main__':
    rule=int(sys.argv[1])
    {'prepare':prepare,'block':block,'join':join}[sys.argv[2]](rule,*map(int,sys.argv[3:]))
