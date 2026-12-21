"""Independent all-integer upper certificate for the mixed three-round design.

Use Python integers, downward hypergeometric probabilities from factorial
enclosures and upward coefficients on 1,v,v^2. This is separate from the
mode recurrence, variance formula, and Bernstein basis of third_bound.cpp.
  python3 src/third_certificate.py block 1 50000
  python3 src/third_certificate.py verify
No model data, NumPy, or compiled dependencies.
"""
import csv,math,sys,time
from pathlib import Path
from fractions import Fraction as Ratio
from panel_independent import hg

HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'results/third'
n=50_000;N=n//2;L=11_250;r=n-L
D=1<<34;F=1<<64


def ceil(a,b):return -(-a//b)


def plan(k):
    if k==0:return 4
    # No numerical square root. Compare the defining expression with
    # each candidate integer l, using radical isolation and squaring.
    den=r+2*k
    def feasible(l):
        gap=50*(l*den-k*n)
        if gap<=0:return True
        diff=gap-(125-4*k)*den
        return diff<=0 or diff**2<=k*(75*den)**2
    a,b=0,L//2
    while a+1<b:
        q=(a+b)//2
        if feasible(q):a=q
        else:b=q
    return min(a+1,(L-1)//2)


J=tuple(plan(k) for k in range(r+1))
assert 3<=min(J)<=max(J)<L//2 and sorted(J)==list(J)
assert J[900]*4<=L


def region(a,m,k):
    avg=m*k//a
    pad=34+12*math.isqrt(m*(a-m)*k*(a-k)//(a*a*(a-1)))
    return range(max(avg-pad,0,k+m-a),min(avg+pad,m,k)+1)


def coeff(m,k,z,j0,j1):
    """Scaled coefficients at observed k and hidden z, small k only."""
    h0=2*j0;h=2*j1;s=L-h;C=m-z
    checked=min(j1,C);a=C-k
    assert 0<=a<=s and 0<=z<=h
    # q is the average of the deletion weights for the two possible
    # next bits at the block boundary. Use a raw second moment for Z/G.
    qt=n*((a*s+k*a)*(n-h0)+k*(s-a)*(n-h))
    qd=s*(n-h)*(n-h0)
    qerr=qt-m*qd
    G=h-2*checked
    et,ed,st,sd=0,1,0,1
    if G:
        def f(c):
            if c<0 or c>=j1-1:return 0
            return (h-2*c)*min(10+c,20)
        off=a*f(C-1)
        slope=(s-a)*f(C)+off
        et=slope*z-off*h;ed=20*s*h
        st=slope**2*z*((h-1)+(G-1)*(z-1))-2*off*slope*z*G*(h-1)+off**2*G*h*(h-1)
        sd=(20*s)**2*G*h*(h-1)
        assert st>=0
    md=max(checked,1)*max(1,m-1)
    mt=qt*qt*(m-checked)
    scale=D*N
    A=ceil(scale*st,m*m*sd)
    B=ceil(scale*(2*et*qerr*qd*md+mt*ed),m*m*ed*qd*qd*md)
    C2=ceil(scale*(qerr**2*md-mt),m*m*qd*qd*md)
    return A,B,C2


def big(m,k):
    # z=m-C is hypergeometric on the last h positions. A second
    # moment for q-m, then bound the verification term separately.
    j=J[k];h=2*j;h0=2*J[k-1];s=L-h
    b=m-k
    # q(z)-m = (x-y*z)/d
    d=s*(n-h)*(n-h0)
    x=m*n*s*(n-h0)-k*n*(s-b)*(h-h0)-m*d
    y=n*(s*(n-h0)+k*(h-h0))
    mu=h*b
    var=h*b*s*(L-b)
    qt=(x*L-y*mu)**2*(L-1)+y*y*var
    qd=(d*L)**2*(L-1)
    # q>=C and q<=C*w, w=n/(n-h). Bound
    # P=E[(q-C)^2/C + m-C + q^2 (C-J)_+/(CJ)]
    # by (w-1)^2 E C + E z + w^2 E[C(C-J)+]/J.
    ec=m*L-mu
    term=0
    if m>j:
        gap=ec-j*L
        vv=ceil(var,L-1)
        # E[C(C-J)+] = J E(C-J)+ + E((C-J)+)^2.
        # The second term <= Var(C) + (E C-J)_+^2.
        y0=gap+math.isqrt(gap*gap+vv)+1
        term=min(m*L*y0,j*L*y0+2*vv+2*max(gap,0)**2)
    pt=2*L*j*(h*h*ec+mu*(n-h)**2)+n*n*term
    pd=2*L*L*j*(n-h)**2
    # m/(m-1) P >= E[q²(m-checked)/(checked*(m-1))].
    A=ceil(D*N*qt,m*m*qd)
    B=ceil(D*N*pt,m*(m-1)*pd)
    return 0,B,A-B


def maximize(m,a,b,c):
    cand=[0,m]
    if c<0:
        k=m*b//(-2*c)
        cand.extend((max(0,min(k,m)),max(0,min(k+1,m))))
    return max((ceil(a*m*m+b*m*i+c*i*i,m*m),i) for i in cand)


def prove(m):
    first=hg(n,m,r)
    a=b=c=mass=0
    for k in region(n,m,r):
        prob=first(k)
        if not prob:continue
        if k>900:
            x,y,z=big(m,k)
            a+=prob*x;b+=prob*y;c+=prob*z;mass+=prob
            continue
        for coin,w in ([(3,1),(4,19)] if k<2 else [(4,20)]):
            jm=J[k-1] if k>=2 else coin
            j=J[k] if k else coin
            sub=hg(L,m-k,2*j)
            for z in region(L,m-k,2*j):
                p=prob*sub(z)*w//(20*F)
                if not p:continue
                co0,co1,co2=coeff(m,k,z,jm,j)
                mass+=p;a+=p*co0;b+=p*co1;c+=p*co2
    lost=F-mass
    assert 0<=lost<F
    fee=ceil(16*N*D*lost,F)
    a=ceil(a,F);b=ceil(b,F);c=ceil(c,F)
    val,t=maximize(m,a,b,c)
    return (m,t,a,b,c,lost,fee,val+fee,D,F)


def block(first,last):
    start=time.monotonic()
    assert 1<=first<=last<=n
    name=f'python_{first}_{last}.csv'
    with (OUT/name).open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['m','t','A','B','C','missing','fee','total','D','F'])
        best=0
        for m in range(first,last+1):
            row=prove(m);w.writerow(row)
            if row[7]>best:best=row[7];witness=(m,row[1])
            if m%1000==0:print(m,best/D,witness,time.monotonic()-start)
    print('complete',name,best,D,witness,time.monotonic()-start)


def verify():
    for source in ['python','bound']:
        by={}
        for p in sorted(OUT.glob(source+'_*.csv')):
            with p.open() as f:
                for item in csv.DictReader(f):
                    v={k:int(q) for k,q in item.items()}
                    m=v['m'];d=v['D']
                    a,b,c=v['A'],v['B'],v['C']
                    if source=='bound':a,b,c=a,2*(b-a),a+c-2*b
                    val,t=maximize(m,a,b,c)
                    assert v['total']==val+v['fee'] and val==ceil(a*m*m+b*m*v['t']+c*v['t']**2,m*m)
                    assert v['fee']*v['F']>=16*N*d*v['missing']>=0
                    assert m not in by
                    by[m]=(Ratio(v['total'],d),Ratio(v['fee'],d),v['t'])
        assert set(by)==set(range(1,n+1))
        q,m,t=max((z[0],k,z[2]) for k,z in by.items())
        worst=max(z[1] for z in by.values())
        print('verified',source,q,m,t,float(q),'max fee',float(worst))
        assert q<Ratio(99,100)
        if source=='python':backup=by
        else:
            print('largest bound difference',float(max(abs(z[0]-backup[m][0]) for m,z in by.items())))
            with (OUT/'verified.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['m','t','certified','python','fee_first','fee_second'])
                for i in range(1,n+1):
                    z=by[i];v=backup[i]
                    w.writerow([i,t if i==m else z[2],str(z[0]),str(v[0]),str(z[1]),str(v[1])])


if __name__=='__main__':
    if sys.argv[1]=='block':block(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='verify':verify()
    else:raise ValueError

