"""Independent checks for the stopped pilot (105) and the four arms (107)."""
from fractions import Fraction as F
import numpy as np
from math import comb,isqrt
from itertools import combinations
import stopped_audit as f
import pilot_certificate as c
import stopped_ci
import xn_method as xn
from xn import order,N,ARMS

def test_rule():
    lengths=set()
    for p in f.LOOKS:
        for H in range(p+1):
            L=f.length(p,H)
            assert L==c.length(p,H)
            assert L<=3*(N-p)//4 and L<N-f.BATCH
            lengths.add(L)
    annual=0
    for L in lengths:
        c0=np.arange(N-L+1,dtype=np.int64)
        ideal=(c0*53*N)//(52*(N-L)+106*c0)
        exact=np.minimum(1+ideal,(L-1)//2)
        actual=np.fromiter((f.reserve(L,r)//2 for r in range(N-L+1)),np.int64)
        np.testing.assert_array_equal(exact,actual)
        assert np.all(np.diff(actual)>=0)
        annual+=len(actual)
        for q in (0,1,5,91,351,N-L):
            assert c.cap(L,q)==actual[q]
    print('Verified reserves',annual,'lengths',len(lengths))
    for p in f.LOOKS:
        for H in (64,min(p,179),p):
            L=f.length(p,H);R=N-p
            for b in (0,1,(R-L)//2,R-L):
                t=H+b;h=f.reserve(L,t)
                h0=f.reserve(L,t-1) if b else h
                for a in (0,1,L-h):
                    expected=F(H)+F(a*R,R-h)
                    expected+=b*(F(a,L-h)*F(R,R-h)+(1-F(a,L-h))*F(R,R-h0))
                    assert F(*f.total(p,H,L,t,h,t+a))==expected

def test_count():
    # Exact census of small stopping times and the *order*-level estimate
    # using realized boundary indicators, plus its symmetrization.
    hist=0
    for n in range(7,15):
        for m in range(n+1):
            q=raw=0
            for ix in combinations(range(n),m):
                y=[int(i in ix) for i in range(n)]
                p=2 if sum(y[:2]) else 3
                L=3+sum(y[:p])%(n-2-p)
                H=sum(y[:p]);k=sum(y[:n-L])
                h=lambda v:1+(v*7+H)%(L-1)
                a=sum(y[n-L:n-h(k)]);C=k+a;R=n-p
                w=lambda v:F(R,R-h(v))
                raw+=H+a*w(k)+(k-H)*w(k-1+y[n-L])
                q+=H+(C-H)*w(k)-(k-H)*(1-F(a,L-h(k)))*(w(k)-w(k-1))
                hist+=1
            assert q==raw==m*comb(n,m)
    print('Exact ordered screens',hist)

def test_masks():
    pos=np.arange(N)
    trials=0
    for sid in range(6):
        for m in (0,1,2,5,14,60,170,500,896,2000,8300,21840,25003,38392,49999,50000):
            bits=np.stack([pos<m,pos%7<2,pos%5==0])
            for method in range(4):
                counted=np.zeros_like(bits,dtype=bool)
                waves=[];hits=[]
                def read(b):
                    current,old=b.current,b.previous
                    assert not counted[0,current].any() and not counted[1:,old].any()
                    if old.size:
                        assert not hits and counted[0,old].all() and bits[0,old].all()
                        hits.extend(old)
                    counted[0,current]=True
                    counted[1:,old]=True
                    assert counted.sum()<=N
                    waves.append(len(current))
                    return bits[0,current],bits[1:,old]
                rec=xn.masks(sid,method,read)
                assert rec['cost']==int(counted.sum()) and rec['waves']==len(waves)
                q=F(*rec['q'])
                a=order(sid)
                np.testing.assert_array_equal(np.where(counted[0])[0],np.sort(a[:sum(waves)]))
                if method==2:
                    ix=np.cumsum(1+2*bits[0,a])
                    stop=int((ix<=N).sum())
                    assert stop==rec['parameters']['admitted']
                    np.testing.assert_array_equal(a[:stop][bits[0,a[:stop]]],hits)
                    assert F(len(hits)*N,stop)==q
                elif method==3:
                    assert len(waves)<=4 and sum(waves)%xn.K==0
                    stop=sum(waves)
                    assert stop+2*len(hits)>xn.LIMIT
                    assert stop-xn.K+2*bits[0,a[:stop-xn.K]].sum()<=xn.LIMIT
                elif method==1:
                    assert len(waves)<=4
                    r=f.audit(lambda ix:bits[0,ix],[lambda ix:bits[1,ix],lambda ix:bits[2,ix]],xn.RNG(sid,method))
                    np.testing.assert_array_equal(hits,r.verified)
                    assert r.total==q and r.cost==rec['cost']
                    np.testing.assert_allclose(r.rates((~bits[1:,r.verified])),r.fractions,atol=1e-16,rtol=1e-15)
                    g=f.audit(lambda ix:bits[0,ix],[lambda ix:bits[2,ix]],xn.RNG(sid,method))
                    assert g.fractions[0]==r.fractions[1] and g.cost==r.cost
                else:assert len(waves)<=3
                if m==0:assert q==0
                if m==N:assert q==m
                trials+=1
    print('Verified physical mask simulations',trials)

def test_grouped():
    t=0
    for n in range(6,19):
        k=n//6+1
        limit=n-3*k
        for m in range(n+1):
            total=0
            for ix in combinations(range(n),m):
                stop=0;C=0
                while stop+2*C<=limit:
                    stop+=k
                    C=sum(i<stop for i in ix)
                assert stop+2*C<=n
                total+=xn.grouped_count(n,k,limit,stop//k,C)
                t+=1
            assert total==comb(n,m)*m
    print('Exact equal-group paths',t)

def test_ci():
    ix=np.arange(N)
    for m in (0,1,20,100,400,1040,4345,10000,30002,49999,50000):
        r=f.audit(lambda a:a<m,[lambda a:a%2==0,lambda a:a>=23],np.random.default_rng(m))
        z=stopped_ci.Study.from_result(r)
        inv=stopped_ci.Inversion(z)
        assert z.j==r.j and F(*z.score)==r.total
        for b in range(0,z.r+1,1+z.r//23):
            s,left,right=inv.axes[:,b].tolist()
            c0=z.H+b
            h=f.reserve(z.L,c0)
            for k in (left,left-1,right,right+1):
                if 0<=k<=s:
                    q=F(*f.total(z.p,z.H,z.L,c0,h,c0+k))
                    assert (q>=r.total)==(k>=left) and (q<=r.total)==(k<=right)
        ci=inv.intervals()
        for l,u in ci:assert 0<=l<=u<=N
        if m in (0,N):assert ci[-1][0]<=m<=ci[-1][1]
        print('CI',m,z.p,z.H,ci)

if __name__=='__main__':
    test_masks();test_rule();test_count();test_grouped();test_ci()
    print('OK')
