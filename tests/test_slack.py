"""Three checks of notes 95-96: paths, independent rational moments, and costs."""
import math,itertools,time,sys
from fractions import Fraction as F
from collections import defaultdict
import slack
import stats_io as io

def hyper(n,m,s):
    assert 0<=m<=n and 0<=s<=n
    return [(k,F(math.comb(m,k)*math.comb(n-m,s-k),math.comb(n,s)))
            for k in range(max(0,s+m-n),min(m,s)+1)]


def rational(d,m):
    """Measure via draw counts. The marks are integrated analytically.

    A conditional linear estimator has intercept A, sum of its weights B
    and sum of squared weights D. Its second moment averages pairwise
    products under the uniform random assignment of t marked hit IDs.
    """
    n,W,e,L=d.n,d.W,d.e,d.L
    tot=F(0);z=[F(0) for _ in range(6)]
    for k,p in hyper(n,m,n-L):
        h,mix=d.plan(k)
        s=L-h
        for a,r in hyper(L,m-k,s):
            C=k+a
            j=min(C,h//W+e)
            for I,w in hyper(s,a,1):
                z0=e-(C+1-I);z1=e-C
                extra=min(h,max(0,h+W*z0)) if mix else 0
                match=min(h,max(0,z0)) if mix else 0
                elder=min(h,max(0,h+W*z1)) if mix else 0
                match0=min(h,max(0,z1)) if mix else 0
                cost=n-h+j*W+extra+match*W
                assert cost<=n+W*e
                for D,v in hyper(h,m-C,match):
                    for u,g in hyper(h-match,m-C-D,extra-match):
                        for l,y in hyper(C,a,j):
                            prob=p*r*w*v*g*y;tot+=prob
                            if d.kind=='expanded':
                                base=F(C,max(1,j));late=base*F(L-match0,s)
                                A=F(u,2)-F((elder-match0)*a,2*s)
                                B=D+(j-l)*base+l*late
                                E=D+(j-l)*base**2+l*late**2
                            else:
                                hm=h if k==0 else d.plan(k-1)[0]
                                # Compute via conditional deletion averages.
                                Q=(a+F(a,s)*k)*F(n,n-h)+F(s-a,s)*k*F(n,n-hm)
                                A=F(0);B=Q+D+u-F(a*elder,s)
                                E=B**2/max(1,j+D)
                            for ix,q in enumerate([A,B,A*A,2*A*B+E,B*B-E,cost]):
                                z[ix]+=prob*q
    assert tot==1
    res={}
    for t in range(m+1):
        v=F(t,max(1,m))
        u=F(t*(t-1),max(1,m*(m-1)))
        val=z[0]+z[1]*v
        mse=z[2]+z[3]*v+z[4]*u-t*t
        assert val==t and mse>=0,(d,m,t,val,mse)
        res[t]=val,mse,z[-1]
    return res


def check(d,label):
    n,L,W,e=d.n,d.L,d.W,d.e
    total=defaultdict(lambda:[0,0,0,0])
    paths=0
    mx=0
    for order in itertools.product((0,1,2),repeat=n):
        m=n-order.count(0);t=order.count(2)
        h,mix=d.plan(sum(x>0 for x in order[:n-L]))
        s=L-h;C=sum(x>0 for x in order[:n-h])
        j=min(C,h//W+e)
        weight=F(1,s*math.comb(C,j))
        for I in range(s):
            for subset in itertools.combinations(range(C),j):
                hat,cost=slack.evaluate(d,order,I,subset)
                cuts=total[m,t]
                cuts[0]+=weight
                cuts[1]+=hat*weight
                cuts[2]+=(hat-t)**2*weight
                cuts[3]+=cost*weight
                paths+=1;mx=max(mx,cost)
    worst=F(0);peak=(0,0)
    for m in range(n+1):
        z=rational(d,m)
        for t in range(m+1):
            s,v,a,b=total[m,t]
            assert s==math.comb(n,m)*math.comb(m,t)
            assert (v/s,a/s,b/s)==z[t],(label,m,t,(v/s,a/s,b/s),z[t])
            loss=F(n,W*max(1,m)**2)*a/s
            if loss>worst:worst=loss;peak=(m,t)
    return dict(n=n,W=W,e=e,mode=label,L=L,estimator=d.kind,paths=paths,
                tables=len(total),maxcost=mx,exact=str(worst),K=float(worst),m=peak[0],t=peak[1])


def plans(n):
    for W in range(1,min(n,4)):
        for e in range(min(4,math.ceil(n/W))):
            for tag in ('two','three','large','verylarge','critical'):
                if e==0 and tag not in ('two','three'):continue
                yield slack.make(n,W,e,tag,2.8),tag
            if e>=1:
                for L in sorted(set((max(1,n//2),n-1))):
                    for kind in ('expanded','deletion'):
                        def rule(k,e=e,L=L):
                            h=(1+3*k+k*k)%L if k else min(e-1,L-1)
                            return h,bool(k%3!=1)
                        yield slack.Schedule(n,W,e,L,kind,rule),'artificial-'+kind


if __name__=='__main__':
    n=int(sys.argv[1]);start=time.monotonic()
    out=[]
    for d,t in plans(n):
        out.append(check(d,t))
        if len(out)%8==0:print('checked',n,len(out),t,round(time.monotonic()-start,2))
    io.write(f'slack/small_{n}.csv',out)
    print('verified',n,len(out),sum(r['paths'] for r in out),sum(r['tables'] for r in out),time.monotonic()-start)
