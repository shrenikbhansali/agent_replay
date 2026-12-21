"""Study 119. Alternative integer proof for all three variance modes.
The pilot and conditional calculations adapt the earlier factorial-mass
proof in pilot_certificate.py. All normalized outputs use twice the
desired scale to avoid fractions at odd panel lengths.
"""
from pathlib import Path
from fractions import Fraction
import csv,math,sys,time
from panel_independent import hg,Q as F
from insert_certificate import domain,ceil,ceilroot,gram

n=N=0;D=1<<34
PILOTS=(256,1024,4096,15360)
T=64
OUT=Path(__file__).resolve().parents[1]/'results/assist/innerpy'
HEAD='n,m,P,Q,omitted,fee,D,F,down,nonhit,toll'.split(',')
def length(p,H):
    v=H+7+math.isqrt(4*H)
    L0=ceil(n*2*v,p+2*v)
    power=1<<max(0,(L0-1).bit_length()-4)
    return min(n-PILOTS[-1]-768,3*(n-p)//4,ceil(L0,power)*power)


def cap(L,c,bit):
    return min((L-1)//2,max(1+53*n*c//(52*(n-L)+106*c),c+2 if bit else 1))


def selected(p,H):
    """Lower bound on F Pr(the effective pilot ends at p | H in p)."""
    if H<T:return F if p==PILOTS[-1] else 0
    if p==PILOTS[0]:return F
    prev=PILOTS[PILOTS.index(p)-1]
    mass=hg(p,H,prev)
    return sum(mass(u) for u in range(max(0,H-p+prev),T))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with (OUT/f'pilot{n}.csv').open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow('p,L,bit,c,A,B,E,J,Jm'.split(','))
        for p in PILOTS:
            R=n-p
            groups={}
            for H in range(p+1):
                L=length(p,H)
                assert 2<L<n-PILOTS[-1] and 4*L<=3*R and n-L>=16128
                # Optional truncation. Dropped histories get the same
                # charge as every other probability loss.
                if H<=1024 and (v:=selected(p,H))>0:
                    groups.setdefault((L,int(H>=9)),{})[H]=v
            for (L,bit),accept in groups.items():
                first=min(accept);last=max(accept);kept=0
                for c in range(first,R-L+last+1):
                    j=cap(L,c,bit);jm=cap(L,c-1,bit) if c else j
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
                        out.writerow((p,L,bit,c,A,B,E,j,jm));kept+=1
                print('pilot',p,L,first,last,kept,round(time.monotonic()-start,2),flush=True)


def data():
    bands={}
    with (OUT/f'pilot{n}.csv').open() as f:
        it=csv.reader(f);next(it)
        for row in it:
            p,L,bit,c,A,B,E,j,jm=map(int,row)
            bands.setdefault((p,L,bit),{})[c]=(A,B,E,j,jm)
    return [(n-p,l,min(r),max(r),r) for (p,l,bit),r in bands.items()]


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
    mass=U=V=Z=0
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
            if m<n-1:Z+=nonhit(m,c,R,L,*item)*pr
    loss=F-mass
    assert 0<=loss<F
    # P uses q^2/j-2q+m and Q uses (q-m)^2. Both are nonnegative
    # and at most 16m^2 because C<=q<=4m, j>=1 unless q=C=0.
    fee=ceil(loss*(16*N*D),F)
    P=ceil(U,F);Q=ceil(V,F)
    L=ceil(Z,F);toll=ceil(loss*D*n**3,F*m*(n-m)) if m<n-1 else 0
    # Conditional Q up, then one final upward rounding, costs <2 units.
    return (n,m,P,Q,loss,fee,D,F,max(0,Q-2),L,toll)


def nonhit(m,c,R,L,A,B,E,j,jm):
    z=L-(m-c);l=n-m
    if z==0:return 0
    h=2*j;s=L-h
    k=R-h;k0=R-2*jm
    # Rounded-up coefficients, with both differences taken before rounding.
    G=1<<41
    w=ceil(G*R,k)
    delta=ceil(G*R*(k0-k),k*k0)
    pre=G*G*((n-R-c)*A+B)+w*w*((R-L)*A-B)
    late=gram(A,B,E,w*s,delta)
    assert min(pre,late)>=0
    return ceil(D*n*h*z*(pre*(L-1)*s+late*(z-1)),
                m*l*(l-1)*L*(L-1)*G*G*s*A)


def block(lo,hi):
    assert 1<=lo<=hi<=n
    bands=data();start=time.monotonic()
    with (OUT/f'b{n}_{lo}.csv').open('x',newline='')as f:
        wr=csv.writer(f);wr.writerow(HEAD)
        for m in range(lo,hi+1):
            row=prove(m,bands)
            wr.writerow(row)
            if m%500==0:print('complete',m,round(time.monotonic()-start,2),flush=True)
    print('finished',n,lo,hi,round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    n=N=int(sys.argv[1])
    assert 48848<=n<=48850
    if sys.argv[2]=='prepare':prepare()
    elif sys.argv[2]=='single':block(int(sys.argv[3]),int(sys.argv[4]))
    elif sys.argv[2]=='both':
        from multiprocessing import get_context
        lo,hi=map(int,sys.argv[3:5]);mid=(lo+hi)//2
        with get_context('fork').Pool(2) as workers:workers.starmap(block,[(lo,mid),(mid+1,hi)])
    else:raise ValueError
