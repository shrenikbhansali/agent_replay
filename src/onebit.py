"""375. Estimating nonlinear coverage with single-action feedback. Only query equivalences enter."""
from types import SimpleNamespace as NS
import itertools,collections,numpy as np
def layout(orders,bags):
    assert len(orders)==len(bags)
    where={};groups=[];bag=[];col=[]
    for i,(g,b)in enumerate(zip(orders,bags)):
        if g<0:
            assert b<0;col.append(-1);continue
        assert b>=0
        if g not in where:
            where[g]=len(groups);groups.append([]);bag.append(b)
        j=where[g];assert bag[j]==b
        col.append(j);groups[j].append(i)
    buckets=collections.defaultdict(list)
    for i,x in enumerate(bag):buckets[x].append(i)
    buckets=[np.asarray(v,int)for v in buckets.values()if len(v)>1]
    k=len(groups);w=np.zeros((k+1+len(buckets),k),int)
    w[1:k+1]=np.eye(k,dtype=int)
    for i,u in enumerate(buckets):w[1+k+i,u]=1
    lifted=np.column_stack([w,np.zeros(len(w),int)])[:,col]
    return NS(groups=groups,buckets=buckets,k=k,worlds=w,lift=lifted,col=np.array(col,int))
def best(a,f):
    """Best worst-case absolute bias of a one-action estimate. Return one witness."""
    k=a.k;x=np.asarray(f,float)
    assert x.shape==(len(a.worlds),)and np.isfinite(x).all()
    c=x[1:k+1]-x[0]
    rho=(x-x[0]-a.worlds@c)[k+1:]
    d=np.array(list(map(len,a.buckets)),float)
    z=np.r_[0.,-rho/(d-1)]
    w=np.r_[1.,(d+1)/(d-1)]
    pair=np.abs(z[:,None]-z)/(w[:,None]+w)
    e=float(pair.max());lo=np.max(z-w*e);hi=np.min(z+w*e)
    assert lo<=hi+1.e-10
    u=(lo+hi)/2
    corrections=np.zeros(k)
    for i,b in enumerate(a.buckets):
        corrections[b]=((d[i]-1)*u+rho[i])/(d[i]+1)
    cf=c+corrections-u;start=x[0]+u
    fitted=start+a.worlds@cf
    assert np.isclose(np.max(np.abs(fitted-x)),e,atol=1.e-9,rtol=1.e-9)
    return NS(bias=e,intercept=float(start),coeff=cf,original=c,rho=rho,values=x,mean=fitted)
def terms(a,b):
    terms=[((i,),c)for i,c in enumerate(b.original)if c!=0]
    terms.extend((tuple(g[:2]),c)for g,c in zip(a.buckets,b.rho)if c!=0)
    return terms
def one(b,prob,j,reward,center=None):
    """Evaluate an affine estimate. center must be fixed before this task's verdict."""
    if j is None:
        assert np.allclose(b.coeff,0)
        return b.intercept
    if center is None:center=np.zeros(len(b.coeff))
    return b.intercept+b.coeff@center+b.coeff[j]*(reward-center[j])/prob[j]
def two(a,b,j,test):
    acts=terms(a,b)
    if not acts:return b.values[0]
    idx,v=acts[j]
    return b.values[0]+len(acts)*v*int(all(test(z)for z in idx))
def exact_bias(a,A,B):
    """Specialization to the change in coverage, including a zero-arm comparator."""
    counts=[]
    for panel in [A,B]:
        member=set(a.col[list(panel)])
        counts.append(np.asarray([sum((j in member)for j in v)for v in a.buckets]))
    return np.maximum(0,counts[1]-1)-np.maximum(0,counts[0]-1)
def coverage(a,cols):
    if not len(cols):return np.zeros(len(a.worlds),int)
    return a.lift[:,list(cols)].max(1)
def cartesian(labels,n=0):
    if n==0:yield ();return
    for prefix in cartesian(labels,n-1):
        for x in range(1+min(labels-1,max(prefix,default=-1)+1)):yield prefix+(x,)
def verify():
    import agent_signals
    from scipy.optimize import linprog
    rng=np.random.default_rng(375)
    calls=collections.Counter()
    def test(a,f):
        h=best(a,f);k=a.k
        M=np.column_stack([np.ones(len(f)),a.worlds])
        # Independent LP. The only variables are response-specific returned estimates for each query.
        if k:
            p=rng.dirichlet(np.full(k,2.))
            A=np.concatenate([(1-a.worlds)*p,a.worlds*p],axis=1)
        else:A=M
        B=np.column_stack([np.vstack([A,-A]),-np.ones(2*len(f))])
        out=linprog(np.r_[np.zeros(A.shape[1]),1.],A_ub=B,b_ub=np.r_[f,-f],bounds=(None,None),method='highs')
        assert out.success and abs(out.fun-h.bias)<1.e-7,(out.message,out.fun,h.bias)
        calls['LP']+=1
        calls['exact']+=int(h.bias<1.e-12)
        if k:
            center=rng.random(k)
            v=sum(p[j]*(h.intercept+h.coeff@center+h.coeff[j]*(a.worlds[:,j]-center[j])/p[j])for j in range(k))
            assert np.allclose(v,h.mean,atol=1.e-9,rtol=0)
            l=rng.integers(len(f))
            assert np.isclose(sum(p[j]*one(h,p,j,a.worlds[l,j],center)for j in range(k)),h.mean[l])
        else:assert one(h,[],None,0)==f[0]
        terms0=terms(a,h)
        for y,t in zip(a.worlds,f):
            def query(j):
                assert j not in used and 0<=j<k
                used.append(j);return bool(y[j])
            values=[]
            for i in range(max(1,len(terms0))):
                used=[]
                values.append(two(a,h,i,query))
                assert len(used)<=2
                calls['paths']+=1
            assert abs(np.mean(values)-t)<1.e-9
        return h
    for m in range(7):
        for buckets in cartesian(max(m,1),m):
            a=layout(list(range(m)),buckets)
            full=list(range(m));f=coverage(a,full)
            d=max([1]+[len(z)for z in a.buckets])
            assert abs(test(a,f).bias-(d-1)/(2*d))<1.e-10
            for i in range(6):
                x=np.flatnonzero(rng.random(m)<.5)
                y=np.flatnonzero(rng.random(m)<.6)
                z=coverage(a,x)-coverage(a,y)
                ans=test(a,z)
                counts=exact_bias(a,x,y)
                assert np.array_equal(ans.rho,counts)
                calls['relative_only']+=int(not ans.bias and best(a,coverage(a,x)).bias>0 and best(a,coverage(a,y)).bias>0)
                test(a,rng.integers(-5,6,len(z)))
            calls['partitions']+=1
        print('checked',m,calls,flush=True)
    for it in range(350):
        m=rng.integers(1,13);n=rng.integers(2,26)
        status=rng.integers(-1,m,n)
        bag=np.r_[rng.integers(0,4,m),-1][status]
        a=layout(status,bag)
        x=np.flatnonzero(rng.random(n)<.5);y=np.flatnonzero(rng.random(n)<.6)
        h=test(a,coverage(a,x)-coverage(a,y))
        assert np.array_equal(h.rho,exact_bias(a,x,y))
        test(a,rng.uniform(-3.,4.,len(a.worlds)))
    print('verified',calls,flush=True)
if __name__=='__main__':verify()
