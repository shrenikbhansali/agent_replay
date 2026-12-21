"""Second integer proof for a fixed absolute-error rule, study 116.

Uses a falling-factorial calculation of the final hit count and an
alternative bound for excess observed counts on large samples. Missing
probabilities upper bounded with the independent factorial enclosures.
"""
import csv,sys,time
from math import isqrt
from panel_independent import hg
from balanced_independent import expanded
from count_verify import OUT
from pathlib import Path
n=50_000;N=n//2;F=1<<64;D=1<<36

def divup(a,b):
    assert a>=0 and b>0
    return -(-a//b)

def masses(n,m,s):
    if min(m,s)==max(0,m+s-n):
        # A one-point hypergeometric law has mass exactly one.
        yield min(m,s),F
        return
    a=hg(n,m,s)
    j=m*s//n
    for z in (range(j,min(m,s)+1),range(j-1,max(0,m+s-n)-1,-1)):
        for i in z:
            w=a(i)
            if not w:break
            yield i,w

def small(m,c,j,L,cut):
    a=2*j
    q=h=u=0
    dm=max(m-1,1)
    for z,v in masses(L,m-c,a):
        b=m-z
        if b==0:
            q+=N*D*v;u+=v
            continue
        fixed=min(j,b)
        whole=c>cut
        f=(a-2*fixed)//(3 if whole else 1)
        s=n-a+f
        # The first two moments of the observed Y count in units 1/r.
        r=a*(a-1)
        second=z*(z-1)*f*(f-1)
        first=z*f*(a-1)
        e=b*r+first
        e2=b*b*r+(2*b+1)*first+second
        den=s*s*m*m*r
        total=n*n*e2-2*n*m*s*e+m*m*s*s*r
        q+=v*divup(N*D*total,den)
        if whole and f:
            inv=divup(N*D*n*n*(m*e-e2),den*dm)
        else:
            inv=divup(N*D*n*n*e2*(m-fixed),den*dm*fixed)
        h+=v*inv
        u+=v
    assert 0<=F-u<=65536
    tax=9*N*D*(F-u)
    return divup(q+tax,F),divup(h+tax,F) if m>1 else 0


def check(first,last,R=19400,offset=90,root=10,cut=108,stop=600,folder=OUT):
    L=n-R
    J=[]
    for i in range(R+1):
        v=10*i+offset+isqrt(root*root*i)
        j=min(L//2,(n*v)//(10*R+2*v))
        assert j>0
        J.append(j)
    assert R>=n//3+1 and sorted(J)==J and 0<=cut<stop<R
    before=time.monotonic()
    with (folder/f'independent_{first}.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['m','Q','H','omitted'])
        largest=0
        for m in range(first,last+1):
            q=h=u=0
            for c,v in masses(n,m,R):
                j=J[c]
                if c<=stop:
                    Q,H=small(m,c,j,L,cut)
                elif 2*j==L:
                    Q=divup(D*N*(n*c-R*m)**2,(R*m)**2)
                    H=divup(D*N*(n*c)**2*(m-min(c,j)),(R*m)**2*min(c,j)*(m-1))
                else:
                    Q,H=expanded(m,L,c,j)
                u+=v;q+=v*Q;h+=v*H
            assert 0<=F-u<10000
            tax=9*N*D*(F-u)
            largest=max(largest,F-u)
            w.writerow([m,divup(q+tax,F),divup(h+tax,F) if m>1 else 0,F-u])
            if (m-first)%500==0:
                print('checked',m,'largest missing',largest,'seconds',round(time.monotonic()-before),flush=True)
    print('done',first,last,largest,round(time.monotonic()-before))

if __name__=='__main__':
    a,b=map(int,sys.argv[1:3])
    params=[]if len(sys.argv)==3 else [*map(int,sys.argv[3:8]),Path(sys.argv[8])]
    check(a,b,*params)

