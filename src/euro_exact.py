"""Exact rare risk and rounding-error probabilities. All m <= 20 and t <= m.

No census or random sampling required. Derive seven laws by combinatorial
counting with integer choices. The floating implementation is imported only
after the exact distribution is constructed, to test consistency.
"""
from functools import lru_cache
from fractions import Fraction as F
from math import comb,isqrt
from collections import defaultdict
from pathlib import Path
import sys
import stats_io as io

N=50000
METHODS=['dense','balanced','stopped','quota','regularized','cautious','sparse']
RATES=[F(v,100)for v in (30,24,34,12)]
ROOT=io.RES/'euro'

@lru_cache(maxsize=100000)
def draw(n,good,slots):
    assert 0<=good<=n and 0<=slots<=n
    return [(v,F(comb(slots,v)*comb(n-slots,good-v),comb(n,good)))
            for v in range(max(0,slots+good-n),min(slots,good)+1)]

def quota(m):
    for c in range(m+1):
        for r in range(3):
            k=N-2*c-r
            if N-k<m-c:continue
            extra=F(m-c,N-k)if r else F(1)
            if not extra:continue
            yield extra*F(comb(k,c)*comb(N-k,m-c),comb(N,m)),F(N*c,k),c

def stopped(m):
    p=16384;R=N-p
    assert m<64
    for H,p1 in draw(N,m,p):
        v=H+7+isqrt(4*H)
        L=next(x*2**l for l in range(16)for x in range(8,16)if x*2**l*(p+2*v)>=2*N*v)
        assert L<3*R/4
        def h(c):
            return 2*min((L-1)//2,1+int(F(53*N*c,52*(N-L)+106*c)))
        for b,p2 in draw(R,m-H,R-L):
            c=H+b
            U=h(c);s=L-U
            for a,p3 in draw(L,m-c,s):
                w=F(R,R-U)
                # Count each hit in the third block at the undeleted
                # weight and split the others at the boundary.
                q=H+a*w
                if b:
                    q+=b*(a*w+(s-a)*F(R,R-h(c-1)))/s
                yield p1*p2*p3,q,min(c+a,U//2)

def balanced(m):
    assert m<=32
    for i,L in enumerate([11200,14800,17800,18200]):
        r=N-L
        A=[35,45,40,50][i]
        for c,p1 in draw(N,m,r):
            J=([3,4,5,5][i]if c==0 else (int(F(10*N*c,r+2*c))+isqrt(225*c)+A)//10)
            assert 2*J<=L
            for b,p2 in draw(L,m-c,L-2*J):
                C=c+b
                f=(2*J-2*min(C,J))//3
                for more,p3 in draw(2*J,m-C,f):
                    j=min(C,J)+more
                    yield RATES[i]*p1*p2*p3,F(j),j

def plug(m,method):
    r=47500 if method=='sparse'else N//3
    for c,p1 in draw(N,m,r):
        if method=='dense':
            s=int(F(N*r,r+2*c));J=(N-s)//2
        else:
            v={'regularized':c+1,'cautious':c+7+isqrt(4*c),'sparse':c}[method]
            J=int(F(N*v,r+2*v))
            if method=='sparse':J+=2+isqrt(c)//2
            s=N-2*J
        assert s>=r
        for b,p2 in draw(N-r,m-c,s-r):
            j=min(b+c,J)
            yield p1*p2,F(N*(b+c),s) if j else F(),j

def grouped(m,k):
    seq={'quota':quota,'balanced':balanced,'stopped':stopped}.get(k,lambda x:plug(x,k))(m)
    by=defaultdict(F)
    for weight,q,j in seq:
        assert weight>0 and 0<=j<=m and ((not j)==(not q))
        by[q,j]+=weight
    assert sum(by.values())==1
    return by

def mark(m,t,law):
    p=F(0);s=F(0);z=F(0);a=F(0);b=F(0);e=F(0)
    # Only the probabilities use thresholds, no estimator is rounded.
    for (q,j),prob in law.items():
        for r,w in draw(m,t,j):
            delta=q*r/max(1,j)-t
            weight=w*prob
            p+=weight
            s+=weight*delta*delta;z+=weight*delta
            if 2*abs(delta)>=1:a+=weight
            if abs(delta)>=1:b+=weight
            if abs(delta)>=5:e+=weight
    assert p==1 and 0<=e<=b<=a<=1 and s>=0
    return dict(mse=s,bias=z,half=a,one=b,five=e)

def block(first,last):
    assert 0<=first<last<=21
    rows=[];original=[];maxerr=0.
    for m in range(first,last):
        options={k:grouped(m,k)for k in METHODS}
        import euro_law
        import point_law
        floating=euro_law.law(m)
        for t in range(m+1):
            for k,v in options.items():
                val=mark(m,t,v)
                if k in ['quota','stopped']:assert val['bias']==0
                numeric=point_law.raw(floating[k],t)
                diff=abs(float(val['mse'])-numeric)
                assert diff<=max(2e-14,5e-12*numeric),(k,m,t,diff,numeric)
                maxerr=max(maxerr,diff)
                head=dict(m=m,t=t,method=k,states=len(v))
                original.append(dict(**head,**val))
                rows.append(dict(**head,**{key:float(p)for key,p in val.items()},diff=diff))
        print('ok',m,'states',sum(map(len,options.values())),'max diff',maxerr,flush=True)
    io.write(f'euro/rare_{first}_{last}.csv',rows)
    io.write(f'euro/rational_{first}_{last}.csv',original)


def combine():
    for tag in ['rare','rational']:
        rows=[r for f in sorted(ROOT.glob(tag+'_*_*.csv'))for r in io.csv_rows(f)]
        table={(int(v['m']),int(v['t']),v['method']):v for v in rows}
        order=[(m,t,k)for m in range(21)for t in range(m+1)for k in METHODS]
        assert set(table)==set(order) and len(table)==len(rows)
        if tag=='rare':print('max difference',max(float(q['diff'])for q in rows))
        io.write('euro/'+tag+'.csv',[table[a]for a in order])
    for m in (1,3,6,10,20):
        for t in (1,m)if m>1 else [1]:
            ref=F(table[(m,t,'quota')]['mse'])
            for k in METHODS:
                row=table[(m,t,k)]
                mse=F(row['mse'])
                if m==1 and k=='quota':assert mse==F(1,24999)
                print(m,t,k,'root ratio',round(float(mse/ref)**.5,5),'p>=1/2',float(F(row['half'])))

if __name__=='__main__':
    if sys.argv[1:] == ['combine']:combine()
    else:block(*map(int,sys.argv[1:3]))

