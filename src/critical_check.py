"""Check the critical three-round asymptotics with finite count identities.

Synthetic counts, not model scores. The low-count routine enumerates the
actual terminal histories in the mixed/deletion branch, including more than
one hidden hit. It compares these moments with the one-hit approximation and
the limiting answer at the same m/log N. All values are ordinary floating
point; these are checks, not certificates.
"""
from math import log,exp,ceil,floor,sqrt,comb,prod,fsum
from pathlib import Path
import sys,math,functools
import numpy as np
import stats_io as io
from critical import rate_threshold,rate,terms
import slack


def pmf(n,m,s):
    """Number of hits among s of n when m positions are hits: by ratios."""
    lo=max(0,m+s-n);hi=min(m,s)
    k=(s+1)*(m+1)//(n+2)
    assert lo<=k<=hi
    weights=[0.]*(hi-lo+1);weights[k-lo]=1.
    for j in range(k+1,hi+1):
        weights[j-lo]=weights[j-lo-1]*(((s-j+1)*(m-j+1))/(j*(n-s-m+j)))
    for j in range(k-1,lo-1,-1):
        weights[j-lo]=weights[j-lo+1]*(((j+1)*(n-s-m+j+1))/((s-j)*(m-j)))
    total=fsum(weights)
    return [(v+lo,z/total) for v,z in enumerate(weights) if z>1.e-290]


def split(h,F,G,z):
    assert 0<=F<=G<=h and z<=h
    if F==G==0:yield 0,0,1.;return
    if F==h:yield z,0,1.;return
    if G==h and F==0:yield 0,z,1.;return
    for f,p in pmf(h,z,F):
        if h==F:yield f,0,p
        else:
            for g,q in pmf(h-F,z-f,G-F):yield f,g,p*q


def low(d,m):
    """Coefficients of v^2 and v(1-v) in scaled relative risk."""
    n,W,L,e=d.n,d.W,d.L,d.e
    N=n//W
    chis=[];theta=[];many=[];bias=[];mass=[]
    # m is tiny compared with L. P(k) can be much smaller than 1/N.
    assert m<=log(N)**4 and m<L
    for k,r in pmf(n,m,n-L):
        h,extra=d.plan(k);s=L-h
        assert extra and m<s
        hm=d.plan(max(k-1,0))[0]
        # Never form 1+O(1/N) and then subtract one.
        dw=h/(n-h)-hm/(n-hm)
        b=m-k
        J=e+h//W
        for z,w in pmf(L,b,h):
            C=m-z;a=b-z;j=min(C,J)
            q0=-z+C*(h/(n-h))-k*((s-a)/s)*dw
            for I,u in ((0,(s-a)/s),(1,a/s)):
                if not u:continue
                G,F,U,V=slack.lengths(n,W,e,h,k,a,I,True)
                assert G+W*(F+j)<=h+W*e
                for v,g,gp in split(h,F,G,z):
                    pr=r*w*u*gp
                    dif=q0+v+g-a*(U/s)
                    jstar=j+v
                    if not jstar:assert dif==-m
                    vm=((m-jstar)/(jstar*(m-1))) if jstar and m>1 else 0.
                    ca=pr*N*(dif/m)**2
                    cb=pr*N*(1+dif/m)**2*vm
                    chis.append(ca); theta.append(cb); bias.append(pr*N*dif/m);mass.append(pr)
                    if z>=2:many.append(ca+cb)
    assert abs(fsum(mass)-1)<5.e-12
    assert abs(fsum(bias))<5.e-9*max(1,m),(n,W,e,m,fsum(bias))
    return fsum(chis),fsum(theta),fsum(many),fsum(bias)


def series(j):
    rows=[]
    for exponent in [48,80,144,288,576]:
        N=1<<exponent;ell=log(N)
        W=[1,2,16,1<<(exponent//3)][j]
        n=N*W
        for y in [4,8]:
            beta=1/W;c=1.7/((1+beta)*log(y))
            e=floor(c*ell)
            d=slack.make(n,W,e,'critical',y)
            # Memoize the root solve, while keeping the original rule exactly.
            d=slack.Schedule(n,W,e,d.L,d.kind,functools.lru_cache(None)(d.rule))
            assert d.L==n//y
            for target in [.45,1.,1.8,5.]:
                m=round(target*ell);theta=m/ell
                P,Q,many,bias=low(d,m)
                s=max(1-e/m,0)
                t=rate_threshold(1/y,theta,1+ell**(-.25))/theta-1
                excess=max(0,t-(1+beta)*max(e/m-1,0.))
                finite=max(abs(P-s),abs(Q-s-excess))
                tlim=rate_threshold(1/y,target)/target-1
                l0=max(0,1-c/target)
                l1=max(0,tlim-(1+beta)*max(0,c/target-1))
                lim=max(abs(P-l0),abs(Q-l0-l1))
                rows.append(dict(j=j,exponent=exponent,W=W,y=y,e=e,m=m,target=target,
                       P=P,Q=Q,multiple=many,bias=bias,proxy_P=s,proxy_Q=s+excess,
                       limit_P=l0,limit_Q=l0+l1,finite_error=finite,limit_error=lim))
        block=rows[-8:]
        print('low',j,exponent,'proxy',max(r['finite_error'] for r in block),
              'limit',max(r['limit_error'] for r in block),'multiple',max(r['multiple'] for r in block))
    assert len(rows)==40
    assert max(r['finite_error'] for r in rows[-8:])<.04
    io.write(f'slack/critical_low_{j}.csv',rows)


if __name__=='__main__':
    series(int(sys.argv[1]))

