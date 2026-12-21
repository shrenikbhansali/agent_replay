"""Post-commitment control suite for the two-predecessor audit.

All exact variances are in squared proportions of finite cases. In a row
with charge vector (1,w1,w2), one full verification after Y costs W=w1+w2.
Accounting by tokens and observed runtime is handled separately.
"""
import numpy as np
import stats_io as io
import sent_risk as sr
import dense,reserve
import cohort_law as full
import quota

CAPS=(.05,.1,.25,.50)
TAGS=('T1','T2','U1','U2')


def from_record(row,strict=False):
    prefix='strict' if strict else 'n'
    counts=np.array([int(row[f'{prefix}{v:03b}']) for v in range(8)])
    n=int(counts.sum());m=int(counts[1::2].sum())
    one,two=map(int,[counts[1]+counts[3],counts[1]+counts[5]])
    up1,up2=map(int,[counts[4]+counts[6],counts[2]+counts[6]])
    if not strict:
        assert int(row['n'])==n and int(row['m'])==m
        assert tuple(int(row[v]) for v in TAGS)==(one,two,up1,up2)
    return n,m,counts,(one,two),(up1,up2),np.array([[one,counts[1]],[counts[1],two]])


def quotas(n,m,overlap,W,amount=None):
    """Classical longest prefix rule with cost increment W."""
    if amount is None:amount=n
    s,c,p,e=full.states(n,m,amount,W)
    g=overlap/max(m,1)
    u=np.diag(g)
    A=float(p@((c/s-m/n)**2))
    B=float(p@((m-c)*c/s**2)/max(1,m-1))
    M=(A-B)*np.outer(u,u)+B*g
    assert abs(float(p@(c/s))-m/n)<1e-9
    if min(s)>1:
        np.testing.assert_allclose(A,p@((1/s-1/n)*(c/s)*(1-c/s)*s/(s-1)),rtol=3e-9,atol=3e-16)
    if W==len(g):np.testing.assert_allclose(M,full.law(n,m,overlap,amount)['mse'],rtol=3e-9,atol=3e-16)
    return dict(mse=M,accepted=float(p@s),verified=float(p@c),rejected=float(p@e),
                cost=float(p@(s+e+W*c)),screened=float(p@(s+e)))


def reserve_risk(n,m,overlap,W):
    """Curved reservation estimator. Count dispersion and conditional composition."""
    space=reserve.coefficients(n,W,m)
    g=overlap/max(m,1)
    u=np.diag(g)
    M=(space['A']-space['B'])*np.outer(u,u)+space['B']*g
    return dict(mse=M,accepted=space['accepted'],verified=space['checked'],rejected=space['rejected'],
                cost=space['calls'],screened=space['screened'])


def srs(n,ts,rows):
    return np.array([sr.srs(n,t,rows) for t in ts])/n**2


def static(n,m,ts,y,x,coef):
    return np.array([sr.nested(n,t,m,y,x,c) for t,c in zip(ts,np.broadcast_to(coef,len(ts)))])/n**2


def controls(row,prices,*,proxy=None,migration=False,strict=False):
    n,m,counts,ts,us,gram=from_record(row,strict)
    W=sum(prices[1:]);assert prices[0]==1
    rows=[]
    def add(name,loss,**kw):
        assert np.isfinite(loss).all() and min(loss)>=-1.e-14
        rows.append(dict(method=name,**dict(zip(TAGS,loss)),**kw))
    def screen(name,y,x):
        v=[dense.screen(n,t,m,y,x).item() for t in ts]
        add(name,v,screen=y,capacity=x)
    pairs=n//(1+W)
    add('uniform',srs(n,ts+us,pairs),screen=pairs,capacity=pairs,cost=(1+W)*pairs)
    for name,func in [('quota',quotas),('reserve',reserve_risk)]:
        values=func(n,m,gram,W)
        loss=values.pop('mse')
        add(name,np.diag(loss),cov=loss[0,1],**values)
    if not migration:
        assert W==2
        # Split the cap into three independent quota executions. A repeat
        # consumes another call in this deliberately conservative comparison.
        amounts=(n//3+(n%3==2),n//3+(n%3>0),n//3)
        assert sum(amounts)==n
        v=quotas(n,m,gram,W,amounts[0])
        rev=[quota.law(n,m-t+u,u,q) for t,u,q in zip(ts,us,amounts[1:])]
        total=v['cost']+sum(r['calls'] for r in rev)
        assert total<=n+1.e-8
        add('split',list(np.diag(v['mse']))+[r['mse'] for r in rev],cost=total)
    a,z,u,_=full.static_design(W)
    y=int(a*n);x=int(z*n)
    assert y+W*x<=n and x>0
    add('batch',static(n,m,ts,y,x,u),screen=y,capacity=x,coef=u,cost=y+W*x)
    for key,e in [(str(v),v) for v in CAPS]+[('oracle_m',min(.5,max(1/n,m/n)))]+([] if proxy is None else [('proxy',proxy)]):
        y,x,u=dense.sizes(n,n,W,e,False)
        add('batch_'+key,static(n,m,ts,y,x,u),screen=y,capacity=x,coef=u,cost=y+W*x)
        y,x,u=dense.sizes(n,n,W,e,True)
        screen('twobatch_'+key,y,x)
    grid=(*sr.FRACTIONS,) if not migration else (.10,.20,.30,.40,.50,.60,.70,.80,.90,.95)
    for frac in grid:
        y=min(int(np.rint(frac*n)),n-W)
        screen('screen_'+str(frac),y,(n-y)//W)
    y=max(pairs,min(n-W,n-W*m))
    assert y>=1
    screen('oracle_cap',y,(n-y)//W)
    check=next(r for r in rows if r['method']=='quota')
    for t in TAGS[:2]:assert check[t]<=rows[-1][t]+1e-13
    y,x,v=dense.best_screen(n,m,ts,n,price=W)
    add('oracle_screen',v,screen=y,capacity=x)
    both=np.arange(1,n//(W+1)+1)
    large=n-W*both
    coeff=np.array(ts)/max(m,1)
    options=np.stack([sr.nested(n,t,m,large,both,u) for t,u in zip(ts,coeff)])/n**2
    j=options.max(axis=0).argmin()
    add('oracle_nested',options[:,j],screen=large[j],capacity=both[j],
        coef1=coeff[0],coef2=coeff[1],cost=n)
    for item in rows:
        if "capacity" in item:assert item["screen"]+W*item["capacity"]<=n,item
        if "cost" in item:assert item["cost"]<=n+1.e-7,item
    return rows


def interval(row,*,migration=False,units=1):
    w=20 if migration else 2
    n=int(row['n']);s=int(row['K' if migration else 'k']);c=int(row['C'])
    j=int(row['J']) if migration else c
    counts=tuple(int(row['f'+str(i)]) for i in [1,2])
    results=[]
    for kind,num,adj in [('marginal',1,False),('joint',1,True),('study',units,True)]:
        delta=.05/num
        if migration:
            assert j==reserve.reviews(n,w,c)
            tail=delta/(6 if adj else 4)
            lo,hi=reserve._bounds(n,w,s,c,tail)
            reg=[reserve._single(lo,hi,j,v,tail) for v in counts]
        else:
            reg,(lo,hi)=full.intervals(n,n,s,c,counts,delta,adj)
        for i,(a,b) in enumerate(reg,1):
            t=int(row['T'+str(i)])
            estimate=float(row['t'+str(i)])
            assert abs(estimate-c/s*counts[i-1]/max(j,1))<1e-14
            results.append(dict(type=kind,predecessor=i,n=n,K=s,C=c,J=j,f=counts[i-1],m=int(row['m']),
                       est=estimate,T=t,true=t/n,error=estimate-t/n,
                       low=a,high=b,width=(b-a)/n,low_m=lo,high_m=hi,
                       covered=int(a<=t<=b),covered_m=int(lo<=int(row['m'])<=hi)))
    return results
