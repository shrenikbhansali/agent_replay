"""Retrospective controls using cheap classifier scores and reference labels."""
from wili import *
import sys,math
import stats_io as io
import panel_risk as pr
from wili_report import observed,descriptor


def neyman(n,targets,budget):
    """Integer full-profile problem in disjoint strata for two outcomes.

    For a weighted sum of variances take one per stratum, then the
    highest remaining marginal reductions. The sorted gains are exactly
    decreasing in the number sampled from a given stratum. A scalar
    bisection yields both an achievable design and a dual lower bound
    for the maximum over coordinates. Losses in squared counts.
    """
    n=np.asarray(n,dtype=np.int64)
    t=np.asarray(targets,dtype=np.float64)
    if min(n)<2 or budget<len(n) or budget>sum(n) or t.shape!=(2,len(n)):raise ValueError
    A=t*(n-t)*n/(n-1.)
    ids=np.repeat(np.arange(len(n)),n-1)
    j=np.concatenate([np.arange(1,x,dtype=np.float64) for x in n])
    gains=A[:,ids]/(j*(j+1))
    extra=budget-len(n)
    low,high=0.,1.
    best=math.inf;dual=-math.inf
    seen=set()
    for iteration in range(54):
        lam=0. if iteration==0 else 1. if iteration==1 else (low+high)/2
        if extra:
            v=lam*gains[0]+(1-lam)*gains[1]
            z=np.argpartition(v,len(v)-extra)[len(v)-extra:]
            b=np.bincount(ids[z],minlength=len(n))+1
        else:b=np.ones_like(n)
        assert (b<=n).all() and b.sum()==budget
        risk=(A*(1./b-1./n)).sum(1)
        if best>max(risk):
            best=max(risk)
            sol=(risk,b.copy())
        dual=max(dual,lam*risk[0]+(1-lam)*risk[1])
        if risk[0]>risk[1]:low=lam
        else:high=lam
        if high<=low:break
    assert dual<=best+1.e-8
    return sol[0],sol[1],dual


def groups(y,x,z,margin):
    age=np.argsort(margin,kind='stable')
    slices=np.array_split(age,10)
    counts=[]
    for ix in slices:
        a=y[ix];u=(x[ix]==0)&(a==1);v=(z[ix]==0)&(a==1)
        counts.append((len(ix),int(a.sum()),int(u.sum()),int(v.sum()),int((u&v).sum())))
    return counts,slices


def evaluate(t,data,rates,fn,proxy):
    target=data[0].astype(bool)&(data[1:]==0)
    keys=fn['y'][table(t)]
    bad=proxy['pred'][table(t)]!=keys
    gap=proxy['gap'][table(t)]
    assert np.all(bad[gap<0]) and not np.any(bad[gap>0])
    y,x,z=data
    strata,ids=groups(y,x,z,gap)
    sub=[]
    for i,(ix,c) in enumerate(zip(ids,strata)):
        a,m,v,u,b=c
        sub.append(dict(task=t,dataset=TASKS[t],decile=i+1,n=a,m=m,T1=v,T2=u,both=b,proxy=int(bad[ix].sum()),
                         gapmin=gap[ix].min(),gapmax=gap[ix].max()))
    details=[]
    for name,w in rates:
        costs=sum(w[1:]);B=N//sum(w)
        info=descriptor(t,name,w)
        d=np.array(strata,dtype=np.int64).T
        n,m,v,u,c=d
        best,k,dual=neyman(n,d[2:4],B)
        def add(method,mse,**others):
            loss=np.asarray(mse)/N**2
            details.append(dict(**info,W=costs,method=method,T1=loss[0],T2=loss[1],pp=100*math.sqrt(max(loss)),**others))
        add('neyman',best,lower=dual/N**2,design=' '.join(map(str,k)),cost=sum(w)*B)
        A=d[2:4]*(n-d[2:4])*n/(n-1.)
        k=n//sum(w)
        add('strat_uniform',(A*(1/k-1/n)).sum(1),cost=sum(w)*sum(k),design=' '.join(map(str,k)))
        for method,f in [('strat_quota',pr.quotas),('strat_reserve',pr.reserve_risk)]:
            cost=0.;variance=np.zeros(2)
            for a,b,j,h,q in strata:
                s=f(a,b,np.array([[j,q],[q,h]]),costs)
                cost+=s['cost']
                variance+=a*a*np.diag(s['mse'])
            assert cost<=N+1.e-6
            add(method,variance,cost=cost)
        # SRS of B paired rows augmented by a control with known mean.
        # This routine uses the true optimal coefficient only for an oracle benchmark.
        xhat=bad-bad.mean()
        coef=target@xhat/max(float(xhat@xhat),1.e-14)
        residual=target-coef[:,None]*xhat
        add('proxy_oracle',residual.var(1,ddof=1)*(1/B-1/N)*N**2,coef1=coef[0],coef2=coef[1],cost=B*sum(w))
    desc=[]
    for role,bit in [('Y',y),('X1',x),('X2',z),('proxy',bad),('majority',keys!=np.argmax(np.bincount(keys)))]:
        item=dict(task=t,dataset=TASKS[t],model=role,n=N,m=int(bit.sum()),error=float(bit.mean()))
        if t==0:
            english=keys==0
            assert english.sum()==125 and np.array_equal(english,fn['lang'][table(t)]=='eng')
            item.update(english=int(english.sum()),misses=int(bit[english].sum()),miss_rate=bit[english].mean(),
                  false_positive=int(bit[~english].sum()),fpr=bit[~english].mean(),
                  balanced=(bit[english].mean()+bit[~english].mean())/2)
        desc.append(item)
    return sub,details,desc


def run():
    rows,bits,rates=observed()
    fn=restore(BASE/'keys.npz',load(BASE/'inputs.json')['keys'])
    proxy=restore(BASE/'proxy.npz',load(BASE/'proxy.json')['file'])
    parts=[];records=[];base=[]
    for t in range(len(rows)):
        sub,details,desc=evaluate(t,bits[:,table(t)],rates,fn,proxy)
        parts.extend(sub);records.extend(details);base.extend(desc)
        print(TASKS[t],[(x['model'],x['m'],x.get('misses')) for x in desc])
    io.write('wili/proxy_strata.csv',parts);io.write('wili/proxy.csv',records);io.write('wili/accuracy.csv',base)


if __name__=='__main__':run()
