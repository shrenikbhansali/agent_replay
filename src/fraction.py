"""Rational bounds for the strict proportional-review gap on a binary comparison.

The grid search only proposes candidate witnesses. The final inequalities are
evaluated by the rational tangents of a convex-concave variational problem.
"""
from stats_io import *
from fractions import Fraction as F
from math import isqrt
import time


def phi(r,q):return r/(q+(1-q)*r)-r

def dr(r,q):return q/(q+(1-q)*r)**2-1

def dq(r,q):return -r*(1-r)/(q+(1-q)*r)**2

def weighted(fun,r,q,l,d,sign=1):return l*fun(r,q)+(1-l)*d*sign*fun(1-r,q)


def find_r(q,l,d,steps=29):
    a=np.zeros_like(q)
    b=np.ones_like(q)
    for _ in range(steps):
        c=(a+b)/2
        pos=weighted(dr,c,q,l,d,-1.)>0
        a=np.where(pos,c,a);b=np.where(pos,b,c)
    return (a+b)/2


def choices(alpha,b,lam,steps=28):
    assert 0<alpha<1 and 0<b<1
    d=b*b
    low=np.full_like(lam,max(0.,2*alpha-1.))
    hi=np.full_like(lam,min(1.,2*alpha))
    both=np.stack((lam,1-lam))
    for _ in range(steps):
        qm=(low+hi)*.5
        q=np.stack([qm,2*alpha-qm])
        r=find_r(q,both,d,steps=steps+2)
        a,c=weighted(dq,r,q,both,d)
        smaller=a<c
        low=np.where(smaller,qm,low);hi=np.where(smaller,hi,qm)
    qm=(low+hi)*.5
    q=np.stack([qm,2*alpha-qm])
    r=find_r(q,both,d,steps=steps+2)
    val=weighted(phi,r,q,both,d).mean(0)
    return val,q,r


def snap(u,den):return F(round(float(u)*den),den)


def bound(alpha,b,lam,q1,r1,r2):
    """Tangent certificate. r2 refers to disagreement in type 2."""
    q2=2*alpha-q1
    assert 0<q1<=1 and 0<q2<=1 and 0<r1<1 and 0<r2<1 and 0<=lam<=1
    val=slack=slope=0
    for i,(q,r,l) in enumerate([(q1,r1,lam),(q2,r2,1-lam)]):
        val+=weighted(phi,r,q,l,b*b)
        g=weighted(dr,r,q,l,b*b,-1)
        slack+=max(-g*r,g*(1-r))
        slope+=(1-2*i)*weighted(dq,r,q,l,b*b)
    low=max(0,2*alpha-1)
    high=min(1,2*alpha)
    lower=val+min(slope*(low-q1),slope*(high-q1))
    return max(F(0),lower/2),(val+slack)/2


def enclose(alpha,b,L=4096,prec=10**11):
    assert L%2==0
    # Symmetry of lambda -> 1-lambda. The two probabilities on a cell are
    # dominated by (1+1/L) times their prescribed interior grid weights.
    grid=np.arange(1,L//2+1)/(L+1)
    val,q,r=choices(float(alpha),float(b),grid,steps=35)
    lo=hi=F(0)
    witness=None
    for i in range(len(grid)):
        l=F(i+1,L+1)
        q1=min(min(F(1),2*alpha)-F(1,prec),max(max(F(0),2*alpha-1)+F(1,prec),snap(q[0,i],prec)))
        r1,r2=[max(F(1,prec),min(1-F(1,prec),snap(u,prec))) for u in r[:,i]]
        a,v=bound(alpha,b,l,q1,r1,r2)
        assert a<=v
        if a>lo:
            lo=a
            witness=(l,q1,r1,r2)
        hi=max(hi,v)
    hi*=F(L+1,L)
    scale=10**12
    # round Q² outwards, using integer root bounds on alpha
    p=isqrt(alpha.numerator*scale**2//alpha.denominator)
    Qlo=(1+b*b)*F(scale-p-1,scale+p+1)/2
    Qhi=(1+b*b)*F(scale-p,scale+p)/2
    assert Qhi>=Qlo>0 and hi>=lo>0
    a=int(lo*scale);c=int(hi*scale)+1
    d=int(Qlo*scale);e=int(Qhi*scale)+1
    row=dict(alpha=float(alpha),weight=float(b),L=L,Csq_lo=a/scale,Csq_hi=c/scale,
        Qsq_lo=d/scale,Qsq_hi=e/scale,ratio_lo=d/c,ratio_hi=e/a,
        Csq_lower_int=a,Csq_upper_int=c,Qsq_lower_int=d,Qsq_upper_int=e,den=scale,
        **dict(zip(['lambda1','q1','agree1','differ2'],map(float,witness))))
    return row


def curve():
    lam=np.linspace(0.,.5,1001)
    for b in [.10,.25,.40,.60,.80]:
        for alpha in [.001,.005,.01,.02,.05,.10,.15,.20,.25,.30,.40,.50,.60,.70,.80,.90,.95,.98,.99,.999]:
            val,q,r=choices(alpha,b,lam)
            psi=(1-np.sqrt(alpha))/(1+np.sqrt(alpha))
            Q2=(1+b*b)*psi/2
            j=val.argmax()
            assert Q2>=val[j]-1e-8
            yield dict(alpha=alpha,weight=b,Qsq=Q2,Csq=val[j],ratio=Q2/val[j],lambda1=lam[j],
                       q1=q[0,j],agree1=r[0,j],differ2=r[1,j])


def main():
    # Float pictures and separately certified examples.
    t=time.monotonic()
    cases=[]
    for alpha in [F(1,50),F(1,20),F(1,10),F(1,4),F(1,2),F(3,4),F(9,10)]:
        row=enclose(alpha,F(2,5))
        print(float(alpha),row['ratio_lo'],row['ratio_hi'],round(time.monotonic()-t,2))
        cases.append(row)
    write('fraction_cert.csv',cases)
    assert all(r['ratio_lo']>1. for r in cases[:5])
    table=list(curve())
    write('fraction_curve.csv',table)
    print('checked',len(table),'largest observed',max(table,key=lambda z:z['ratio']))


if __name__=='__main__':main()
