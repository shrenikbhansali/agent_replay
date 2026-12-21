"""Independent 114 proof with factorial enclosures, factorial moments and Cauchy-Schwarz.

At most one job per mixture component. Outputs lead to the same bound
with a separate derivation of the conditional composition moment.
"""
from math import comb,isqrt
from pathlib import Path
from functools import lru_cache
import csv,sys,time
from panel_independent import hg
T=50_000;P=1<<64;scale=1<<36
D=scale*25_000
OUT=Path(__file__).resolve().parents[1]/'results/threeway'
# (number of screens in first wave, reserve at c=0, constant in tenths)
cfg=[(38_800,3,35),(35_200,4,45),(32_200,5,40),(31_800,5,50)]

def up(a,b):
    assert a>=0 and b>0
    return -(-a//b)

def planned(i):
    first,base,d=cfg[i]
    arr=[base]
    for c in range(1,first+1):
        count=500000*c//(first+2*c)
        rad=isqrt(225*c)
        reserve=min((T-first)//2,(count+d+rad)//10)
        arr.append(reserve)
    assert sorted(arr)==arr
    return arr

# Small numbers of verified hits. Integrate over exact combinations, even
# the part of the distribution negligible enough to drop in the outer sum.
@lru_cache(maxsize=None)
def choose(a,b):return comb(a,b) if 0<=b<=a else 0

def raw(m,l,c,j):
    m2=m*m
    h=2*j
    denom=choose(l,m-c)*h*(h-1)
    assert denom>0
    eq=eh=0
    for z in range(max(0,m-c-l+h),min(h,m-c)+1):
        num=choose(h,z)*choose(l-h,m-z-c)
        verified=min(j,m-z)
        f=(h-2*verified)//3
        # d=m-verified-hits_in_extra. Obtain E d and E d² via
        # E of the first two factorial powers of hits_in_extra.
        a=h*(h-1);b=f*z*(h-1);d=f*(f-1)*z*(z-1)
        v=m-verified
        z1=v*a-b
        z2=v*v*a-(2*v-1)*b+d
        eq+=z2*num
        eh+=(m*z1-z2)*num
    return up(D*eq,denom*m2),up(D*eh,denom*m2*max(1,m-1))

def expanded(m,l,c,j):
    t=T-2*j
    v=l-2*j
    denom=l*(l-1)
    # First and second factorial moments of the new count
    first=(m-c)*v*(l-1)
    second=(m-c)*(m-c-1)*v*(v-1)
    h1=c*denom+first
    h2=c*c*denom+(1+2*c)*first+second
    q=up(D*(T*T*h2-2*T*m*t*h1+m*m*t*t*denom),denom*t*t*m*m)
    u=h2-j*h1
    if m<=j:
        tail=0
    elif c>=j:
        tail=u
    else:
        # E C(C-j)_+ = (E C(C-j)+E C|C-j|)/2
        # where all moments are still in units of 1/denom.
        rad=h2*(h2-2*j*h1+j*j*denom)
        root=isqrt(rad);root+=root**2<rad
        tail=(u+root+1)//2
    assert tail>=0
    w=up(D*T*T*(j*(m*h1-h2)+m*tail),denom*t*t*j*m*m*(m-1))
    return q,w

def certificate(i):
    start=time.monotonic()
    k=cfg[i][0];l=T-k;policy=planned(i)
    with (OUT/f'independent_{i}.csv').open('w') as stream:
        w=csv.writer(stream)
        w.writerow(['component','m','Q','H','omitted'])
        maxmiss=0
        for m in range(1,T+1):
            at=hg(T,m,k)
            mode=k*m//T
            loss=comp=mass=0
            for seq in (range(mode,min(k,m)+1),range(mode-1,max(0,m-l)-1,-1)):
                for c in seq:
                    p=at(c)
                    if not p:break
                    j=policy[c]
                    if c<=32:
                        a,b=raw(m,l,c,j)
                    elif 2*j==l:
                        a=up(D*(T*c-k*m)**2,(k*m)**2)
                        b=up(D*(T*c)**2*(m-min(c,j)),(k*m)**2*min(c,j)*(m-1))
                    else:a,b=expanded(m,l,c,j)
                    mass+=p
                    loss+=a*p
                    comp+=b*p
            assert mass<=P and P-mass<10000
            maxmiss=max(maxmiss,P-mass)
            tax=4*D*(P-mass)
            w.writerow([i,m,up(loss+tax,P) if m<T else 0,up(comp+tax,P) if m>1 else 0,P-mass])
            if m%2500==0:
                print('done',i,m,'max missing',maxmiss,'elapsed',int(time.monotonic()-start),flush=True)

if __name__=='__main__':certificate(int(sys.argv[1]))

