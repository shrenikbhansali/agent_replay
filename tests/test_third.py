"""Test the mixed final batch independently of the two certificates."""
import os,sys
from math import comb
from fractions import Fraction as F
from contextlib import contextmanager
import numpy as np
import three_round as tr
from third_certificate import J as independent

def test_schedule():
    for k in range(tr.R+1):
        assert tr.quota(k,4)==independent[k]
        assert tr.quota(k,3)==(independent[k] if k else 3)
    assert tr.extra(901,901,tr.quota(901))==0
    assert tr.extra(900,900,tr.quota(900))>0
    assert tr.extra(1,tr.quota(1)-1,tr.quota(1))==2
    for k,base in [(0,4),(1,4),(1,3),(4,3),(900,4),(901,3)]:
        j=tr.quota(k,base)
        s=tr.L-2*j
        for C in set([k,k+1,j-2,j-1,j,j+1,k+s]):
            if C<k or C>k+s:continue
            g=tr.extra(k,C,j)
            for z in {0,g//2,g}:
                q,d=tr.weights(k,C,z,base)
                # Enumerate the exposed bit instead of using its mean.
                a=C-k
                mean=0
                correction=0
                for i in (0,1):
                    prob=F(a if i else s-a,s)
                    if not prob:continue
                    u=F(tr.N,tr.N-2*j)
                    if k:
                        v=F(tr.N,tr.N-2*tr.quota(k-1+i,base))
                    else:v=0
                    mean+=prob*(a*u+k*v)
                    if g and C-i+2<=j:
                        f=min(F(1),F(1,2)+F(C-i,20))*2*(j-C+i)
                        correction+=prob*f*(F(z,g)-i)
                assert (q,d)==(mean,correction),(k,C,z,base)
    # J(0) occurs in the k=1 adjustment even when it never set the size.
    assert tr.weights(1,1,0,3)[0]!=tr.weights(1,1,0,4)[0]
    assert tr.weights(0,0,0,4)==(0,0)
    assert tr.weights(0,0,1,4)==(0,F(1,2))

@contextmanager
def tiny(n,L):
    state=(tr.N,tr.L,tr.R,tr.quota)
    tr.N=n;tr.L=L;tr.R=n-L
    # Many deliberate jumps down or up, including a final one-slot wave.
    def make(k,initial):
        return 1+(3*k+initial+k*k)%((L-1)//2)
    tr.quota=make
    try:yield
    finally:tr.N,tr.L,tr.R,tr.quota=state

def hg(n,m,s):
    den=comb(n,s)
    for i in range(max(0,m+s-n),min(m,s)+1):
        yield i,F(comb(m,i)*comb(n-m,s-i),den)
def test_tiny():
    paths=0
    for n in range(6,17):
        for L in range(5,n):
            with tiny(n,L):
                for initial in (3,4):
                    for m in range(n+1):
                        cnt=0;mu=0;offset=0
                        for k,u in hg(n,m,n-L):
                            J=tr.quota(k,initial)
                            local=0
                            for a,v in hg(L,m-k,L-2*J):
                                C=k+a
                                g=tr.extra(k,C,J)
                                assert n-2*J+2*min(C,J)+g==n
                                for z,w in hg(2*J,m-C,g):
                                    base,d=tr.weights(k,C,z,initial)
                                    if not C:assert not base
                                    cnt+=u*v*w;mu+=u*v*w*base;local+=v*w*d
                                    paths+=1
                            assert local==0
                            offset+=local*u
                        # Given all these counts successes have mean j t/m.
                        assert cnt==1 and mu==m and offset==0,(n,L,m)
    print('Exact small population count paths',paths)
def test_replay():
    count=0
    fired=set()
    for m in (0,1,2,3,4,5,6,9,32,125,176,812,1001,1390,7000,29000,49999,50000):
        ii=np.arange(tr.N)
        y=ii<m;old=[ii%3!=0,ii%5==1]
        for rep in range(28):
            size=1+(rep%2)
            rng=np.random.default_rng([1233,m,rep])
            observations=[];previous=[]
            def screen(x):
                observations.extend(x)
                return y[x]
            def mark(i):
                def ask(x):
                    previous.append(x.copy())
                    assert y[x].all()
                    return old[i][x]
                return ask
            ans=tr.audit(screen,[mark(i) for i in range(size)],rng)
            ref=np.random.default_rng([1233,m,rep])
            init=3 if ref.integers(20)==0 else 4
            order=ref.permutation(tr.N)
            k=int(y[order[:tr.R]].sum())
            J=tr.quota(k,init)
            C=int(y[order[:tr.N-2*J]].sum())
            check=order[:tr.N-2*J];hits=check[y[check]]
            j=min(C,J)
            idx=ref.choice(hits,j,replace=False) if j else []
            G=tr.extra(k,C,J)
            z=int(y[order[tr.N-2*J:tr.N-2*J+G]].sum())
            assert len(previous)==(size if j else 0)
            for xx in previous:np.testing.assert_array_equal(xx,idx)
            np.testing.assert_array_equal(observations,order[:tr.N-2*J+G])
            assert len(observations)+2*j==ans.cost<=tr.N
            assert (ans.first_hits,ans.observed_hits,ans.extra_hits)==(k,C,z)
            q,d=tr.weights(k,C,z,init)
            exact=[float((q*int((~x[idx]).sum())/max(j,1)+d)/tr.N) for x in old[:size]]
            np.testing.assert_array_equal(ans.fractions,exact)
            fired.add((k==1,init))
            count+=1
    assert len(fired)==4
    print('Physical callback simulations',count)
if __name__=='__main__':
    test_schedule();test_tiny();test_replay()
    print('OK')
