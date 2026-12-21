"""Floating-point conditional risk on a *fixed* census indexed by (m,t).

Independent of the two integer upper bounds. Integrate all design choices
by count recurrences, including the extra mixed-batch observations. These
are counterfactual design expectations, not GPU measurements. Counts are
retained throughout, and converted to percentage points in point_report.
"""
from functools import lru_cache
import math
import numpy as np
from fifty_risk import hyper
from cohort_law import states
import three_round as tr
import stopped_audit as st
import four_round as old
import xn_method as xn
from xn import N as n

assert n==st.N==tr.N==old.N==50000
N=n//2


class Moments:
    def __init__(self,m,name):
        self.m=m;self.name=name
        self.v=np.zeros(13,dtype=np.longdouble)

    def add(self,w,q,j,screen,waves,Qvar=0,d=0,Dvar=0,short=0,extra=0,cost=None):
        m=self.m
        q=np.asarray(q,float);j=np.asarray(j,float)
        if cost is None:cost=screen+2*j
        zero=q-m
        scale=np.maximum(j,1)*max(m-1,1)
        H=(q*q+Qvar)*(m-j)/scale
        items=[1.,zero,d,zero*zero+Qvar,H,zero*d,d*d+Dvar,screen,j,cost,waves,short,extra]
        x=np.array([float(np.sum(w*z)) for z in items])
        self.v+=x

    def finish(self):
        keys='mass bias offset Q H cross D2 screen verified cost waves short extra'.split()
        v={k:float(x/self.v[0]) for k,x in zip(keys,self.v)}
        v['mass']=float(self.v[0]);m=self.m
        assert abs(v['mass']-1)<1.e-9,(self.name,m,v)
        assert abs(v['bias'])<2.e-7 and abs(v['offset'])<1.e-8,(self.name,m,v)
        assert v['cost']<=n+1.e-6 and min(v['Q'],v['H'],v['D2'])>=0
        if not m:assert max(v['Q'],v['H'],v['D2'])<1e-16
        if m==n:assert v['Q']<1.e-13
        # E[(q-m)^2] and (m P−Q)/(m−1) are the two eigencomponents.
        # Use P only when m>=2.
        v.update(m=m,method=self.name,P=((m-1)*v['H']+v['Q'])/max(m,1))
        return v


def raw(r,t,t2=None):
    if t2 is None:t2=t
    v=t/max(r['m'],1)
    spread=t2/max(r['m'],1)-v*v
    assert spread>=-1.e-14
    z=v*v*r['Q']+max(spread,0)*r['H']+2*v*r['cross']+r['D2']
    assert z>=-1.e-8
    return max(0.,z)


@lru_cache(maxsize=64)
def uniform(m):
    s=n//3
    c,w=hyper(n,m,s)
    u=Moments(m,'uniform')
    u.add(w,c*float(n)/s,c,s,1,cost=3*s)
    r=u.finish()
    for t in (1,m//2,m):
        if t<=m:
            assert math.isclose(raw(r,t),(n-s)*t*(n-t)/(s*(n-1)),rel_tol=1.e-9,abs_tol=1.e-8)
    return r


@lru_cache(maxsize=64)
def grouped(m):
    k=xn.K;limit=xn.LIMIT
    u=Moments(m,'groups')
    for t in (1,2,3):
        prev=(t-1)*k
        c,w=hyper(n,m,t*k)
        j=[];q=[];p=[]
        for ct,prob in zip(c,w):
            C=int(ct)
            if prob<1.e-25 or t*k+2*C<=limit:continue
            val=prob;mean=n*C/(t*k)
            if t>1 and min(prev,C)>(limit-prev)//2:
                count,alpha=hyper(t*k,C,prev)
                feasible=count<=(limit-prev)//2
                mass=float(alpha[feasible].sum())
                val=mass*prob
                if val<1.e-25:continue
                mean=float(count[feasible]@alpha[feasible])*n/(prev*mass)
            j.append(C);q.append(mean);p.append(val)
        if j:
            j=np.array(j)
            u.add(np.array(p),np.array(q),j,t*k,t+(j>0))
    return u.finish()


@lru_cache(maxsize=64)
def quota(m):
    s,c,w,r=states(n,m,n,2)
    u=Moments(m,'quota')
    # Its feedback count depends on the *sequence*. This is intentionally
    # blank here. We measure it on trajectories and in separate simulations.
    u.add(w,c.astype(float)*n/s,c,s+r,0)
    ans=u.finish();ans['waves']=''
    return ans


@lru_cache(maxsize=64)
def mixed(m):
    simple=Moments(m,'mixed_base')
    main=Moments(m,'mixed')
    for k,w0 in zip(*hyper(n,m,tr.R)):
        if w0<1.e-25:continue
        k=int(k)
        for start,chance in ([(3,.05),(4,.95)] if k<=1 else [(4,1.)]):
            J=tr.quota(k,start);h=2*J;s=tr.L-h
            z,w=hyper(tr.L,m-k,h)
            C=m-z;j=np.minimum(C,J)
            G=h-2*j if k<=tr.CUT else np.zeros_like(j)
            a=C-k
            yes=a/s
            factor=n/(n-h)
            q=C*factor
            if k:q=q-k*(1-yes)*(factor-n/(n-2*tr.quota(k-1,start)))
            f=lambda r:np.where((r>=0)&(r<=J-2),np.minimum(.5+.05*r,1)*(h-2*r),0)
            off=yes*f(C-1)
            slope=(1-yes)*f(C)+off
            d=np.where(G>0,slope*z/h-off,0.)
            v=np.where(G>0,slope**2*(z/h)*(1-z/h)*(h-G)/(np.maximum(G,1)*(h-1)),0.)
            args=(w*float(w0*chance),q,j,n-h+G,2+((j+G)>0))
            simple.add(*args,short=C>j,extra=G)
            main.add(*args,d=d,Dvar=v,short=C>j,extra=G)
    return main.finish(),simple.finish()


@lru_cache(maxsize=4)
def bands(kind):
    if kind=='previous':
        groups={}
        for H in range(old.P+1):groups.setdefault(old.length(H),[]).append(H)
        return [(old.P,L,min(v),max(v),np.ones(old.P+1)) for L,v in groups.items()]
    result=[]
    for p in st.LOOKS:
        good=np.zeros(p+1);groups={}
        first=st.THRESHOLD if p<st.BATCH else 0
        for H in range(first,min(p,1024)+1):
            if H<st.THRESHOLD or p==st.LOOKS[0]:good[H]=1.
            else:
                h,w=hyper(p,H,p//4)
                good[H]=w[h<st.THRESHOLD].sum()
            if good[H]>1.e-25:groups.setdefault(st.length(p,H),[]).append(H)
        result.extend((p,L,min(v),max(v),good)for L,v in groups.items())
    return result


@lru_cache(maxsize=262144)
def pilot_given(kind,index,c):
    p,L,first,last,good=bands(kind)[index]
    v,w=hyper(n-L,c,p)
    use=(v>=first)&(v<=last)
    if not use.any():return 0.,0.,0.
    v=v[use];w=w[use]*good[v]
    mass=float(w.sum())
    if mass<1.e-25:return 0.,0.,0.
    b=c-v
    mean=float(w@b)/mass
    return mass,mean,float(w@((b-mean)**2))/mass


@lru_cache(maxsize=128)
def four(m,kind='stopped'):
    assert kind in ('stopped','previous')
    reserve=st.reserve if kind=='stopped' else old.reserve
    result=Moments(m,kind)
    for gi,(p,L,first,last,good) in enumerate(bands(kind)):
        R=n-p
        if first>m or last<m-R:continue
        mu=m*p/n
        if mu-24*math.sqrt(mu+1)>last or mu+24*math.sqrt(mu+1)+50<first:continue
        for c,weight in zip(*hyper(n,m,n-L)):
            if weight<1.e-25:continue
            c=int(c)
            joint,b,v=pilot_given(kind,gi,c)
            wt=weight*joint
            if wt<1.e-25:continue
            h=reserve(L,c)
            hm=reserve(L,c-1) if c else h
            s=L-h
            z,w=hyper(L,m-c,h)
            C=m-z;j=np.minimum(C,h//2)
            a=C-c
            coeff=h/(R-h)-(1-a/s)*(R*(h-hm)/((R-h)*(R-hm)))
            q=C+a*(h/(R-h))+b*coeff
            result.add(wt*w,q,j,n-h,3+(j>0),Qvar=v*coeff**2,short=C>j)
    return result.finish()


def all_rules(m):
    return [*mixed(m),four(m),four(m,'previous'),quota(m),grouped(m),uniform(m)]
