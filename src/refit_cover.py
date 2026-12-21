"""293. Certificates for the new optimized learner given a verified archive."""
from dataclasses import dataclass
from collections import defaultdict,deque
import itertools,numpy as np

def cover(src,dst,edges):
    """Min-weight bipartite vertex cover. Dinic flow, only keys in the active graph."""
    if not edges:return set()
    source,sink=object(),object()
    adj=defaultdict(dict);keys=set()
    def add(a,b,c):
        adj[a][b]=float(c);adj[b][a]=0.
    left=set(a for a,b in edges);right=set(b for a,b in edges)
    assert left.isdisjoint(right)
    infinity=1+sum(src[i]for i in left)+sum(dst[j]for j in right)
    for i in left:add(source,i,src[i])
    for j in right:add(j,sink,dst[j])
    for i,j in edges:add(i,j,infinity)
    total=0.
    while True:
        queue=deque([source]);depth={source:0}
        while queue:
            k=queue.popleft()
            for v,c in adj[k].items():
                if v not in depth and c>1.e-12:
                    depth[v]=depth[k]+1;queue.append(v)
        if sink not in depth:break
        todo={k:[v for v,c in adj[k].items()if c>1.e-12 and depth.get(v)==d+1]for k,d in depth.items()}
        def augment(k,w):
            if k==sink:return w
            while todo[k]:
                v=todo[k][-1]
                y=augment(v,min(w,adj[k][v]))
                if y>1.e-12:
                    adj[k][v]-=y;adj[v][k]+=y
                    if adj[k][v]<=1.e-12:todo[k].pop()
                    return y
                todo[k].pop()
            return 0.
        while True:
            z=augment(source,infinity)
            if z<=1.e-12:break
            total+=z
    ans=(left-depth.keys())|(right&depth.keys())
    assert all(i in ans or j in ans for i,j in edges)
    cost=sum(src[i]for i in left&ans)+sum(dst[j]for j in right&ans)
    assert abs(total-cost)<1.e-7*max(cost,1.)
    return ans

def optimal(pos,neg,h,dp,dn,cost=None,tol=0.):
    """Indices can be shared across rows. dm = b_e*(1+z_e) on accepted, b_e*(1-z_e) on rejected."""
    assert len(h)==len(pos)==len(neg)==len(dp)==len(dn)
    assert np.all(dp>0.) and np.all(dn>0.)
    assert not set(pos).intersection(neg)
    required=set(pos[h+dp>-tol])|set(neg[h+dn>-tol])
    remain=h+dp+dn>-tol
    edges={(i,j)for i,j in zip(pos[remain],neg[remain])if i not in required and j not in required}
    if cost is None:cost=defaultdict(lambda:1.)
    decided=cover(cost,cost,edges)
    return required,decided

def all_known(indices,I):return np.fromiter((i in I for i in indices),bool,count=len(indices))
def passes(pos,neg,h,dp,dn,known):
    x=~all_known(pos,known);y=~all_known(neg,known)
    return not ((x|y)&(h+dp*x+dn*y>0)).any()

def fixed_audit():
    rng=np.random.default_rng(293);tested=matched=0
    for n in [2,3,4,7,8,9]:
        for _ in range(40):
            k=rng.integers(1,n)
            E=[(i,j)for i in range(k)for j in range(k,n)if rng.random()<.6]
            if len(E)==0:continue
            i,j=np.array(E).T
            z=rng.integers(-3,4,n)/4;b=rng.integers(1,6,n)/4
            h=rng.integers(-8,3,len(i))/4
            p=b[i]*(1.+z[i]);q=b[j]*(1.-z[j])
            cost=rng.integers(1,9,n)
            must,maybe=optimal(i,j,h,p,q,cost)
            sol=must|maybe
            assert passes(i,j,h,p,q,sol)
            best=cost.sum();intr=set(range(n))
            for m in range(1<<n):
                S={k for k in range(n)if m>>k&1}
                test=all((u in S and v in S)or w+(u not in S)*dp+(v not in S)*dn<=0.
                         for u,v,w,dp,dn in zip(i,j,h,p,q))
                assert test==passes(i,j,h,p,q,S)
                tested+=1
                if test:
                    best=min(best,sum(cost[k]for k in S));intr&=S
            assert sum(cost[k]for k in sol)==best and intr==must
            matched+=1
    return tested,matched

def fresh_audit():
    """Explicit nonnegative scale learning with strong convexity. Check both envelope fits and all certificates."""
    from scipy.optimize import minimize
    rng=np.random.default_rng(317)
    fixed=stops=nonempty=coupled=total=0;maximum=0.
    for trial in range(30):
        n=5
        i=np.repeat([0,1],3);j=np.tile([2,3,4],2)
        A=rng.normal(size=(n,3))
        U=rng.normal(size=n)*2.
        Z=rng.uniform(.1,1.,size=(n,2))
        b0=rng.uniform(.13,.67,size=n)
        vec=rng.uniform(-.95,.95,n);adverse=np.where(np.arange(n)<2,-1.,1.)
        def solve(t,keep=None):
            F=np.column_stack([A,t[:,None]*Z])
            d=U+b0*t
            B=F[j]-F[i];h=.35+d[j]-d[i]
            active=np.ones(len(i),bool)if keep is None else keep
            def loss(x):
                f=np.maximum(h+B@x,0)*active
                return .5*(x@x+f@f),x+B.T@f
            res=minimize(loss,np.zeros(5),jac=True,bounds=[(None,None)]*3+[(0.,None)]*2,
               method='L-BFGS-B',options={'ftol':1.e-15,'gtol':1.e-11,'maxls':60})
            x=res.x
            return x,res.fun,h+B@x,b0+Z@x[-2:]
        x,y,h,b=solve(vec)
        dp=b[i]*(1+vec[i]);dn=b[j]*(1-vec[j])
        must,maybe=optimal(i,j,h,dp,dn)
        if maybe:nonempty+=1
        optimum=100
        for m in range(1<<n):
            k=np.array([bool(m>>j&1)for j in range(n)])
            xt,yt,ht,bt=solve(np.where(k,vec,adverse))
            xo,yo,ho,bo=solve(np.where(k,vec,-adverse))
            active=k[i]&k[j]
            xr,yr,hr,br=solve(np.where(k,vec,adverse),active)
            test=bool((ht[~active]<=0.).all())
            assert test==bool((hr[~active]<=0.).all())
            assert test==passes(i,j,h,dp,dn,set(np.flatnonzero(k)))
            if test:
                optimum=min(optimum,sum(k));stops+=1
                err=max(abs(yt-yo),abs(yr-y),np.max(abs(xo-xt)),np.max(abs(xr-x)))
                assert err<3.e-6,err
                maximum=max(maximum,err)
            else:assert yt-yo>0.
            total+=1
        assert optimum==len(must)+len(maybe)
        fixed+=int(optimum<n)
        coupled+=int(max(x[-2:])>1.e-6)
    print('profile tests',total,'passing certificates',stops,'less than full',fixed,'variable scales',coupled,
          'nonempty covers',nonempty,'max difference',maximum,flush=True)
if __name__=='__main__':
    print('explicit certificates, min-cost matches',*fixed_audit(),flush=True);fresh_audit()

