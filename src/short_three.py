"""Study 114. Balanced three-batch candidate. Experiments from the count law only.
The independent certificate will use integer recurrences, never these floats.
"""
import numpy as np,sys,math
from fifty_risk import hyper
from functools import lru_cache
from math import isqrt
from point_law import n,quota,raw
import stats_io as io

N=n//2
# (outer probability percent, L, initial J, additive parameter in tenths).
SCHEDULE=((30,11200,3,35),(24,14800,4,45),(34,17800,5,40),(12,18200,5,50))
CUT=32
assert sum(x[0] for x in SCHEDULE)==100
def plan(scenario,c,adjust=30):
    _,L,j0,offset=scenario
    R=n-L
    if c==0:return j0
    if c<=CUT:
        return (10*n*c//(R+2*c)+isqrt(225*c)+offset)//10
    return min(L//2,(10*n*c//(R+2*c)+isqrt(c*adjust**2)+10)//10)

def small(m,L,c,J):
    # When c<=32 the estimate is the raw sum carried by the final sample.
    h=2*J
    z,w=hyper(L,m-c,h)
    C=m-z
    f=np.maximum(0,h-2*C)//3
    d=np.where(C>J,m-J,z*(h-f)/h)
    s=np.where(C>J,(m-J)**2,d+z*(z-1)*(h-f)*(h-f-1)/(h*(h-1)))
    return np.array([w@s,w@((m*d-s)/max(1,m-1)),-w@d,w@(m-d),n-h+float(w@(2*np.minimum(J,C)+3*f))])

def large(m,L,c,J):
    # Numerical upper bound uses the same moment inequality as the integer proof.
    c=np.asarray(c,float);J=np.asarray(J,float)
    h=2*J;s=n-h
    x=m-(m-c)*h/L
    v=(m-c)*(L-m+c)*h*(L-h)/(L**2*(L-1))
    bias=(n*x-m*s)/s
    Q=(n/s)**2*v+bias**2
    # integer rounding duplicated here solely to seek trouble cases
    e=x*L;g=np.maximum(0,v*L**2)
    a=e-L*J
    d=(np.ceil(np.sqrt(np.round(a)**2+np.ceil(np.round(g,6))))+np.round(a))/2
    b=np.where(m<=J,0,np.minimum(x*(m-J),x*d/L+v))
    H=(n/s)**2*(x*(m-x)-v+m*b/J)/max(1,m-1)
    return Q,H,bias

def evaluate(m,adjust=30,perm=SCHEDULE):
    q=ho=bias=0.
    for scenario in perm:
        weight,L,j0,a=scenario
        pc,pw=hyper(n,m,n-L)
        worth=pw>1.e-21;pc=pc[worth];pw=pw[worth]
        for c,w in zip(pc,pw):
            if c>CUT:break
            J=plan(scenario,int(c))
            Q,H,b,_,_=small(m,L,int(c),J)
            q+=weight*.01*w*Q;ho+=weight*.01*w*H;bias+=weight*.01*w*b
        c=pc[pc>CUT];w=pw[pc>CUT]
        if len(c):
            J=np.array([plan(scenario,int(v),adjust)for v in c])
            Q,H,b=large(m,L,c,J)
            q+=weight*.01*(w@Q);ho+=weight*.01*(w@H);bias+=weight*.01*(w@b)
    x=m/n
    return q*(N+2*x)/(m*m*(1-x)) if m<n else 0,ho*N/(m*m),bias

def estimate():
    print('weights',SCHEDULE,flush=True)
    print('small')
    for m in range(1,40):
        val=evaluate(m)
        print(m,' '.join(f'{z:.5f}' for z in val))
    for a in (12,15,18,20,25,30,35,40):
        out=[]
        for m in list(range(33,260))+list(range(260,1401,30))+[2000,5000,7500,12000,20000,30000,45000,49000,49999,50000]:
            Q,H,_=evaluate(m,a)
            out.append((Q,H,m))
        print('adj',a,'Q',max(out),'H',max(out,key=lambda r:r[1]),flush=True)

if __name__=='__main__':estimate()

