"""Universal adaptation factors and exact finite two-wave computations for a signed-shift menu."""
from stats_io import *
import math
import itertools
from scipy.integrate import quad
from scipy.special import k1,k0
from scipy.stats import binom
from menu import allocation,shift_constant,shifts,batch_at,verify_batch


def phi_log(x):
    if x<1e-3:
        L=math.log(.5*x)+np.euler_gamma
        return math.log1p(x*x/2*(L-.5)+x**4/16*(L-1.25)+x**6/384*(L-5/3))
    return math.log(x*k1(x))


def beta(k):
    # Integration by parts of the fractional moment Laplace identity.
    def integrand(y):
        x=y/math.sqrt(k)
        if y==0 or x>600:return 0.
        return 2/math.pi*k0(x)*math.exp((k-1)*phi_log(x))
    v,err=quad(integrand,0,np.inf,epsabs=1e-9,epsrel=1e-9,limit=300)
    return v,err


def symmetric_binary(k):
    """Exact D/C in binary example. Recurrence avoids large binomial coefficients."""
    s=np.arange(1,k+1,dtype=float)
    c=1/sum(s**(-1.5))
    b=np.zeros(k)
    ratio=np.ones(k)
    w=c/k/np.sqrt(s)
    for j in range(1,k+1):
        b[j-1]=w@ratio
        if j<k:ratio*=np.maximum(0,(k-j+1-s)/(k-j))
    assert abs(b.sum()-1)<1e-9 and (np.diff(b)<=1e-9).all()
    D=c*(1/s).sum()/math.sqrt(k)
    C=np.linalg.norm(b)
    return dict(D=D,C=C,mult=D/C)


def two_best(u,v,b):
    """Two nonnegative second moments per type, two equal-weight types. u,v are probs of coordinate one."""
    d=b*b
    a,b1=u,d*v
    c,e=d*(1-u),1-v
    def div(a,z,default=.5):
        return np.divide(a,z,out=np.full(np.broadcast(a,z).shape,default),where=z!=0)
    def stationary(x,y):
        return div(np.sqrt(x),np.sqrt(x)+np.sqrt(y))
    grid=np.stack(np.broadcast_arrays(stationary(a,b1),stationary(c,e),div(a-c,a-c+e-b1),.5),axis=-1)
    grid=np.clip(grid,1e-14,1-1e-14)
    s1=a[...,None]/grid+b1[...,None]/(1-grid)
    s2=c[...,None]/grid+e[...,None]/(1-grid)
    which=np.argmin(np.maximum(s1,s2),axis=-1)
    return np.take_along_axis(grid,which[...,None],axis=-1)[...,0]


def check_two():
    rng=np.random.default_rng(391)
    b=np.sqrt(2.)-1
    for u,v in rng.random((120,2)):
        x=two_best(u,v,b)
        m=np.array([[u,(1-u)*b*b],[v*b*b,1-v]])
        opt=allocation(m,np.ones(2)*.5)
        got=np.sqrt(.25*np.max(m[0]/x+m[1]/(1-x)))
        assert abs(got-opt['lower'])<2e-6


def finite():
    # Types have 10^8 cases each. At every frequency grid point half of
    # each metric mass has each sign. Exact moments are enough for the audit.
    b=np.sqrt(2.)-1
    a=np.array([[1.,b],[b,1.]])
    types=[shifts(r) for r in a]
    w=np.ones(2)/2
    m=[t.A@np.full(len(t.f),1/len(t.f)) for t in types]
    val=batch_at(types,w,m)
    verify_batch(types,w,m,val)
    batch=math.sqrt(val['value'])
    blind=allocation(a**2,w)['upper']
    adaptive,_=shift_constant(a,w)
    assert abs(batch-blind)<1e-6
    print('two-type exact C,Q,D',adaptive,batch,blind)
    check_two()
    vals=np.linspace(0.,1.,41)
    u,v=np.meshgrid(vals,vals,indexing='ij')
    true_x=two_best(u,v,b)
    oracle=.25*np.maximum(u/true_x+v*b*b/(1-true_x),b*b*(1-u)/true_x+(1-v)/(1-true_x))
    assert abs(np.sqrt(oracle.max())-adaptive)<1e-6
    uniform=.5*np.maximum(u+b*b*v,b*b*(1-u)+1-v)
    assert abs(np.sqrt(uniform.max())-batch)<1e-6
    ntype=10**8
    rows=[]
    for budget in [8,12,16,24,32,48,64,96,128,192,256,384,512,768,1024,2048,4096,8192,16384,32768,65536]:
        b0=math.isqrt(budget);remainder=budget-2*b0
        # Count the pilot even if some paid answers are repeated during the main wave.
        estimate=.95*np.arange(b0+1)/b0+.05/2
        x=.98*two_best(estimate[:,None],estimate[None,:],b)+.01
        probs=binom.pmf(np.arange(b0+1)[None,:],b0,vals[:,None])
        assert np.allclose(probs.sum(1),1.)
        I=probs@(1./x)@probs.T;J=probs@(1./(1-x))@probs.T
        # Mean residuals vanish at balanced signs. The audit never reads the true u,v.
        m1=.25*(u*I+v*b*b*J)
        m2=.25*((1-u)*b*b*I+(1-v)*J)
        risk=np.maximum(m1,m2)*budget/remainder
        worst=np.unravel_index(np.argmax(risk),risk.shape)
        prior=math.sqrt(.5*budget)
        batch_lower=blind*(1-budget/ntype)*math.sqrt(prior/(1+prior)*budget/(budget+2*prior))
        row=dict(B=budget,pilot_per_type=b0,pilot_fraction=2*b0/budget,
                 batch_asymptotic=batch,adaptive_asymptotic=adaptive,batch_lower=batch_lower,
                 batch_grid=math.sqrt(uniform.max()),adaptive_grid=math.sqrt(risk.max()),
                 pilot_common=math.sqrt(risk[40,40]),pilot_distinct=math.sqrt(risk[40,0]),
                 oracle_common=math.sqrt(oracle[40,40]),oracle_distinct=math.sqrt(oracle[40,0]),
                 worst_u=u[worst],worst_v=v[worst],share_grid_better_than_uniform=float(np.mean(risk<uniform)))
        rows.append(row)
        if budget in [16,64,256,1024,4096,65536]:
            print(budget,round(batch_lower,6),round(batch,6),round(row['adaptive_grid'],6),worst)
    write('menu_finite.csv',rows)


def constants():
    rows=[]
    for k in sorted(set(list(range(1,21))+[2**j for j in range(1,21)]+[50,100,200,500,1000,10000,100000,1000000])):
        v,e=beta(k)
        data=dict(k=k,beta=v,error=e,cost=v**2,asymptotic=math.sqrt(math.log(k)/math.pi))
        if k<=4096:
            data.update(symmetric_binary(k))
            assert data['mult']<=v+1e-8
        rows.append(data)
    assert abs(rows[0]['beta']-1)<1e-8 and abs(rows[1]['beta']-np.pi/(2*np.sqrt(2)))<1e-8
    assert np.all(np.diff([r['beta'] for r in rows])>0)
    for r in rows:
        if r['k'] in (1,2,4,10,32,100,1000,10000,1000000):
            print('factor',r['k'],round(r['beta'],6),round(r['cost'],5),round(r.get('mult',0.),5))
    write('menu_constants.csv',rows)


if __name__=='__main__':
    constants()
    finite()
