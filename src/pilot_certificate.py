"""Four-batch risk bound for the stopped pilot from note 105.

  python3 src/pilot_certificate.py prepare
  python3 src/pilot_certificate.py block 1 50000
  python3 src/pilot_certificate.py join

The middle command can be split into parallel disjoint blocks. Only the
standard library is needed. Uses factorial enclosures in panel_independent.
All probability losses are charged. All numerical comparisons used in the
proof are exact.
"""
from pathlib import Path
from fractions import Fraction
import csv,math,sys,time
from panel_independent import hg,Q as F
from insert_certificate import domain,ceil,ceilroot,gram

n=50_000;N=25_000;D=1<<34
PILOTS=(256,1024,4096,16384)
T=64
OUT=Path(__file__).resolve().parents[1]/'results/pilot/proof'
HEAD='m,t,P,Q,omitted,fee,upper,denominator,probability_scale'.split(',')


def length(p,H):
    v=H+7+math.isqrt(4*H)
    L0=ceil(n*2*v,p+2*v)
    power=1<<max(0,(L0-1).bit_length()-4)
    return min(33_600,3*(n-p)//4,ceil(L0,power)*power)


def cap(L,c):
    return min((L-1)//2,1+53*n*c//(52*(n-L)+106*c))


def selected(p,H):
    """Lower bound on F Pr(the effective pilot ends at p | H in p)."""
    if H<T:return F if p==PILOTS[-1] else 0
    if p==PILOTS[0]:return F
    mass=hg(p,H,p//4)
    return sum(mass(u) for u in range(max(0,H-3*p//4),T))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with (OUT/'pilot.csv').open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow('p,L,c,A,B,E,J,Jm'.split(','))
        for p in PILOTS:
            R=n-p
            groups={}
            for H in range(p+1):
                L=length(p,H)
                assert 2<L<n-PILOTS[-1] and 4*L<=3*R
                # Optional truncation. Dropped histories get the same
                # charge as every other probability loss.
                if H<=1024 and (v:=selected(p,H))>0:
                    groups.setdefault(L,{})[H]=v
            for L,accept in groups.items():
                first=min(accept);last=max(accept);kept=0
                for c in range(first,R-L+last+1):
                    j=cap(L,c);jm=cap(L,c-1) if c else j
                    assert 1<=jm<=j and 2*j<L and R<=4*(R-2*j)
                    interval=domain(n-L,c,p,first,last)
                    if not interval:continue
                    mass=hg(n-L,c,p)
                    A=B=E=0
                    for H in interval:
                        w=mass(H)*accept.get(H,0)//F
                        b=c-H
                        A+=w;B+=w*b;E+=w*b*b
                    assert 0<=A<=F and B*B<=A*E
                    if A:
                        out.writerow((p,L,c,A,B,E,j,jm));kept+=1
                print('pilot',p,L,first,last,kept,round(time.monotonic()-start,2),flush=True)


def data():
    bands={}
    with (OUT/'pilot.csv').open() as f:
        it=csv.reader(f);next(it)
        for row in it:
            p,L,c,A,B,E,j,jm=map(int,row)
            bands.setdefault((p,L),{})[c]=(A,B,E,j,jm)
    return [(n-p,l,min(r),max(r),r) for (p,l),r in bands.items()]


def hinge(m,c,L,J,z,s,h):
    """Bound 2 L² E[C(C-J)_+ | p,L,c] by first and second moments,
    and, for short integer gaps, by a factorial moment of C-c."""
    if J>=m:return 0
    Y=c*L+z*s;delta=Y-J*L
    vv=ceil(z*h*(L-z)*s,L-1)
    e=2*delta if J<=c else min(2*L*(m-J),delta+ceilroot(delta**2+vv))
    if 0<J-c<=35:
        k=J-c+1
        if k>min(z,s):return 0
        e=min(e,ceil(2*L*math.comb(s,k)*math.comb(z,k),math.comb(L,k)))
    assert e>=0
    return min(m*L*e,Y*e+2*vv)


def kernel(R,m,L,c,A,B,E,J,Jm):
    """Conditional upper bounds given the retained mass and its first
    two moments of b. q is bilinear in b and the late count a."""
    z=m-c
    h=2*J;hm=2*Jm;k=R-h;k0=R-hm;s=L-h
    assert 0<=z<=L and 0<s<=L and 0<k<=k0
    d=k*k0*L
    v=R*(h-hm)
    x=-z*d+z*s*R*k0
    y=hm*k*L+v*z
    u=R*k0*s
    q1=gram(A,B,E,x,y)
    q2=gram(A,B,E,u,v)
    qtop=(L-1)*s*q1+z*h*(L-z)*q2
    qbottom=A*d*d*(L-1)*s
    assert min(q1,q2)>=0
    moment=hinge(m,c,L,J,z,s,h)
    # q>=C, q<=R C/k. Thus
    # E[(q-C)^2/C] <= h/k * E[q-C].
    # E[m-C]=h z/L. E[q-C]=E[q-m]+h z/L.
    mean=(x*A+y*B)
    assert mean*L+d*A*h*z>=0
    p1=h*(mean*L+R*A*d*z)
    p1d=k*A*d*L
    p2=R*R*moment;p2d=2*k*k*L*L*J
    ptop=p1*p2d+p2*p1d
    assert ptop>=0
    return ceil(D*N*ptop,m*m*p1d*p2d),ceil(D*N*qtop,m*m*qbottom)


def prove(m,bands):
    mass=U=V=0
    for R,L,lo,hi,rows in bands:
        cases=domain(n,m,n-L,lo,hi)
        if not cases:continue
        prob=hg(n,m,n-L)
        for c in cases:
            item=rows.get(c)
            if item is None:continue
            pr=prob(c)*item[0]//F
            if not pr:continue
            P,Q=kernel(R,m,L,c,*item)
            U+=P*pr;V+=Q*pr;mass+=pr
    loss=F-mass
    assert 0<=loss<F
    # P uses q^2/j-2q+m and Q uses (q-m)^2. Both are nonnegative
    # and at most 16m^2 because C<=q<=4m, j>=1 unless q=C=0.
    fee=ceil(loss*(16*N*D),F)
    P=ceil(U,F);Q=ceil(V,F)
    def risk(t):
        if m==1:return t*Q
        return ceil(t*((m-t)*P+(t-1)*Q),m*(m-1))
    test=[0,m]
    if P>Q:
        v=(m*P-Q)//(2*(P-Q))
        test.extend(max(0,min(m,t)) for t in (v,v+1))
    val,t=max((risk(t),t) for t in test)
    return (m,t,P,Q,loss,fee,val+fee,D,F)


def block(i,j):
    assert 1<=i<=j<=n
    bands=data()
    start=time.monotonic()
    with (OUT/f'batch_{i}_{j}.csv').open('x',newline='') as f:
        wr=csv.writer(f);wr.writerow(HEAD)
        peak=0
        for m in range(i,j+1):
            v=prove(m,bands);wr.writerow(v)
            peak=max(peak,v[6])
            if m%500==0:print('through',m,peak/D,round(time.monotonic()-start,1),flush=True)
    print('K',i,j,peak,D)


def ratios(v):
    m,t,P,Q,loss,fee,top,d,f=v
    assert fee*f>=16*N*loss*d and 1<=m<=n
    sp=Fraction((P+fee)*n,d*(n-1)) if m>1 else Fraction()
    sq=Fraction((Q+fee)*n,d*(n-m)) if m<n else Fraction()
    qp=Fraction(P+fee,d) if m>1 else Fraction()
    qq=Fraction((Q+fee)*(n*N+2*m),d*N*(n-m)) if m<n else Fraction()
    return dict(K=Fraction(top,d),scale_P=sp,scale_Q=sq,quota_P=qp,quota_Q=qq)


def join():
    rows=[]
    for path in OUT.glob('batch_*_*.csv'):
        with path.open() as f:
            it=csv.reader(f);assert next(it)==HEAD
            rows.extend(tuple(map(int,r)) for r in it)
    rows.sort()
    assert [v[0] for v in rows]==list(range(1,n+1))
    assert all(v[-2:]==(D,F) for v in rows)
    with (OUT/'certificate.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(HEAD);wr.writerows(rows)
    summary=[]
    for v in rows:
        summary.append(dict(m=v[0],**ratios(v)))
    with (OUT/'upper.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(summary[0]));wr.writeheader();wr.writerows(summary)
    for name in list(summary[0])[1:]:
        top,m=max((v[name],v['m']) for v in summary)
        print(name,m,top,float(top))
    print('mass lost',max(v[4] for v in rows)/F)


if __name__=='__main__':
    {'prepare':prepare,'block':block,'join':join}[sys.argv[1]](*map(int,sys.argv[2:]))
