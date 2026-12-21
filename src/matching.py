"""Executable checks for the complete support construction of note 58."""
from stats_io import *
from itertools import combinations, permutations, product
from math import factorial, gamma, pi, comb, sqrt, exp
from scipy.special import k1
from scipy.integrate import quad
from scipy.optimize import linear_sum_assignment
from scipy.stats import hypergeom
import local_game as lg
import menu


def triangle():
    a=np.zeros((6,6,3))
    for i in range(3):
        for j in range(3):
            if i==j:continue
            a[2*i:2*i+2,2*j:2*j+2,3-i-j]=[[1,-1],[-1,1]]
    t=menu.Kind(menu.pair_channel(np.ones((6,6),bool)),a.reshape(-1,3))
    m=np.full(12,1/12)
    q,_,_=lg.dual([t],[1],[m])
    assert abs(q-sqrt(2/3))<2e-6
    rng=np.random.default_rng(819644)
    for d in [np.ones(3),*np.eye(3),np.array([1.,1.,.01]),*rng.exponential(size=(25,3))]:
        x=d/np.linalg.norm(d)
        c,_,_=lg.dual([t],[1],[m],common=True,x=x)
        exact=max(2*np.max(x),x.sum())/3
        assert abs(exact-c)<2e-6
        yield dict(x=x[0],y=x[1],z=x[2],common=c,exact=exact,batch=q,price=2/3/(2/3)**2)


def beta(k):
    # Integration by parts at zero, derivative of y K1(y) is -y K0(y).
    from scipy.special import k0
    def f(t):return k*k0(t)*(t*k1(t))**(k-1)
    return 2/(pi*sqrt(k))*quad(f,0,np.inf,epsabs=1e-9,limit=300)[0]


def series():
    for j in range(2,23):
        yield (-1)**j*gamma(j-.5)/(factorial(j)*j**(j-.5))


def limits():
    def loss(t):
        z=t*exp(-t)
        return (z+np.expm1(-z))/t**1.5
    D=sum(series())
    assert abs(quad(loss,0,np.inf)[0]-D)<1e-8
    I=2*sqrt(pi)-D
    assert beta(3)**2<=3*pi**2/20<1.5
    assert abs(beta(2)**2-pi**2/8)<1e-10
    return dict(beta3=beta(3)**2,upper3=3*pi*pi/20,loss=D,integral=I,improved=4/I**2,
                baseline=1/pi,ratio=4*pi/I**2)


def partial(k,s,h):
    p=comb(k-h,s)/comb(k,s)
    q=comb(k-h,s-1)/comb(k-1,s-1)
    d=np.arange(max(0,s+h-k),min(h,s)+1)
    m=hypergeom.pmf(d,k,h,s)
    extra=m@(d*q-1+(1-q)**d)
    assert min(1-p-extra,extra)>-1e-11
    return 1-p,extra


def enumeration(k,s):
    # Enumerate the entire finite type list on small graphs. Ignore internal tags.
    S=list(combinations(range(k),s))
    n=len(S)*k
    blocks=[tuple(j for j,a in enumerate(S) if i in a) for i in range(k)]
    all_forests=[]
    for left in blocks:
        permuted=[]
        for right in permutations(left):
            permuted.append(dict(zip(left,right)))
        all_forests.append(permuted)
    for h in range(1,k+1):
        stats=[]
        # Only the first h permutations enter these computations.
        for choice in product(*all_forests[:h]):
            A=np.zeros((n,n),dtype=int)
            for j,p in enumerate(choice):
                for u,v in p.items():
                    r=np.arange(k)
                    A[k*u+r,k*v+(r+j)%k]+=1
            assert A.max()==1
            a=A.sum(1)
            overflow=(A[a==1].sum(0)-1).clip(0).sum()/n
            cvr=(a>0).mean()
            ix,iy=linear_sum_assignment(A,maximize=True)
            opt=A[ix,iy].sum()/n
            assert opt<cvr-overflow+1e-12
            stats.append([cvr,overflow,opt])
        counts=np.mean(stats,axis=0)
        p,e=partial(k,s,h)
        assert np.allclose([p,e],counts[:2],atol=1e-11,rtol=0)
        yield dict(k=k,s=s,h=h,graphs=len(stats),active=p,collisions=e,maximum=counts[-1],upper=p-e)


def main():
    print(limits())
    write('matching_triangle.csv',triangle())
    write('matching_enumeration.csv',(z for k in [2,3,4] for s in range(1,k+1) for z in enumeration(k,s)))
    write('matching_limits.csv',[limits()])
    write('matching_beta.csv',[dict(k=k,price=beta(k)**2) for k in [1,2,3,4,5,6,7,8,10,12,16,24,32,64,128,256,512,1024]])
    print('every triangle direction, all small graphs verified')


if __name__=='__main__':main()
