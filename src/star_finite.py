"""Finite lower/upper bounds in notes/41 and exact verification up to integer ratios."""
from stats_io import *
from fractions import Fraction as F
from itertools import product
from math import isqrt,comb,sqrt


def upper_expneg(x,steps=96):
    """For x>=0, exp(-x) <= reciprocal partial Taylor sum of exp(x)."""
    assert x>=0
    total=F(1);term=F(1)
    for i in range(1,steps+1):
        term=term*x/i;total+=term
    return 1/total


def root(x,digits=12,up=False):
    scale=10**digits
    x=F(x)
    return F(isqrt(x.numerator*scale*scale//x.denominator)+up,scale)


def bounds(n,k,B,b,eps):
    d=F(1,2*k-1)
    g=d*(1+eps)
    M=B-k*b
    assert M>0
    num=g*g+(k-1)*(g*g+g/(2*n))/(b+1)
    U=num/(1+isqrt(M))**2 if isqrt(M)**2==M else num/(1+root(M))**2
    x=n*d*eps**2/(2+eps)
    credit=max(0,d-F(B,k*n))
    tail=4*(k+1)*upper_expneg(x)
    L=max(F(0),credit**2/(1+root(F(B,k),up=True))**2-tail)
    return dict(n=n,k=k,B=B,b=b,eps=float(eps),pilot=k*b,remaining=M,tail_upper=float(tail),
                batch_rmse_lower=float(root(L,up=False)),two_rmse_upper=float(root(U,up=True)),
                strict=bool(L>U),ratio_MSE_lower=float(L/U),
                batch_lo_times_1e12=int(root(L)*10**12),two_hi_times_1e12=int(root(U,up=True)*10**12))


def posterior_check():
    # Posterior variance in the Beta-binomial sign game by direct summation.
    from scipy.special import betaln
    for a in (1.0,np.sqrt(23),4.):
        for b in (0,1,5,9):
            w=0.
            for z in range(b+1):
                prob=comb(b,z)*np.exp(betaln(z+a/2,b-z+a/2)-betaln(a/2,a/2))
                w+=prob*4*(z+a/2)*(b-z+a/2)/((a+b)**2*(a+b+1))
            assert abs(w-a/(a+1)/(a+b))<=1e-12


def add_one_check():
    grid=list(map(F,['0','1/3','2/3','1']))
    k=3
    counts=[F(1,3),F(1,6),F(1,3)]
    cases=0
    for b in [0,1,2,4]:
        for v in product(grid,repeat=k):
            mom=[F(0)]*k
            for x in product(range(b+1),repeat=k):
                prob=F(1)
                for i in range(k):prob*=comb(b,x[i])*v[i]**x[i]*(1-v[i])**(b-x[i])
                u=[a*a*(c+1) for a,c in zip(counts,x)]
                for j in range(k):mom[j]+=prob*counts[j]**2*v[j]*sum(u)/u[j]
            for j in range(k):
                value=counts[j]**2*v[j]+(1-(1-v[j])**(b+1))/(b+1)*sum(
                    counts[i]**2*(1+b*v[i]) for i in range(k) if i!=j)
                limit=sum(a*a*c for a,c in zip(counts,v))+sum(a*a for i,a in enumerate(counts) if i!=j)/(b+1)
                assert mom[j]==value and value<=limit
                cases+=1
    print('exact add-one pilot moment tests',cases)


def phase_check():
    import local_game as lg
    import cvxpy as cp
    rows=[]
    for k in (2,3,4,8):
        t,m=lg.star(k,True)
        d=1/(2*k-1)
        # Common support function at x_j=1/sqrt(k); other directions are
        # bounded analytically by the oracle rates. The screen applies to
        # the latent joint law, so add the constraint before solving.
        c=lg.Common(t,m)
        s=cp.Parameter(nonneg=True)
        c.prob=cp.Problem(c.prob.objective,c.prob.constraints+[c.p[-1]<=s])
        for x in np.linspace(0.,1.,17):
            s.value=x*(k-1)*d
            got=c(np.ones(k)/np.sqrt(k))
            val=math.sqrt(d*(d+s.value))
            assert abs(got-val)<2e-6
            rows.append(dict(k=k,relative=x,leak=s.value,d=d,C=val,C_check=got,Q=np.sqrt(k)*d,price=k*d/(d+s.value)))
    write('star_curve.csv',rows)
    print('curve tests',len(rows))


if __name__=='__main__':
    import math
    posterior_check();add_one_check()
    phase_check()
    results=[]
    for n,eps in [(10000,F(1,5)),(100000,F(1,10)),(1000000,F(1,20)),(100000000,F(1,100))]:
        for k in [2,4,8,16,32]:
            for B in (16,36,64,100,144,256,400,512,1024,1600,4096,10000,16384,65536,262144):
                if B>n or k>=B:continue
                for method in ('sqrt','integer'):
                    if method=='sqrt':
                        b=isqrt(B)
                        if k*b>=B:continue
                    else:
                        # Optimize the proved bound using only the known problem sizes and cap.
                        g=(1+float(eps))/(2*k-1)
                        b=np.arange((B-1)//k+1)
                        obj=(g*g+(k-1)*(g*g+g/(2*n))/(b+1))/(1+np.sqrt(B-k*b))**2
                        b=int(np.argmin(obj))
                    z=bounds(n,k,B,b,eps)
                    results.append(dict(method=method,**z))
                    if method=='sqrt' and B in [100,400,1024,10000] and n==100000:
                        print(n,k,B,'RMSE',z['batch_rmse_lower'],z['two_rmse_upper'],'MSE ratio >=',round(z['ratio_MSE_lower'],4))
    write('star_finite.csv',results)
