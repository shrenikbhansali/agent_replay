"""Rank-functional certificates on strict lists. No third-party dependencies."""
from fractions import Fraction
from math import comb

def wins(word):
    return sum((len(word)-1-i)*g for i,g in enumerate(word))-comb(sum(word),2)

def counts(word):
    """Integer numerators for all uniform subset sizes starting at 1."""
    return tuple(sum(b*comb(len(word)-1-i,k) for i,b in enumerate(word)) for k in range(len(word)))

def upper(p,n,r,c):
    """Maximizing panel for every budget at C grid wins."""
    assert p>0 and n>0 and r>0 and 0<=c<=p*n*r and int(c)==c
    rows=[[0]*(p+n) for _ in range(r)]
    for j in range(p):
        for y in rows:
            w=min(n,c)
            c-=w
            idx=n-w+j
            assert y[idx]==0
            y[idx]=1
    return tuple(map(tuple,rows))

def endpoints(p,n,r,c):
    low=tuple(tuple(1-x for x in y) for y in upper(n,p,r,p*n*r-c))
    return low,upper(p,n,r,c)

def envelope(p,n,q,k):
    """Sharp upper and lower means in the arbitrary-panel-size problem."""
    q=Fraction(q)
    t=p+n
    assert 0<=q<=1 and n>0 and p>0 and 1<=k<=t
    den=comb(t,k)
    def high(a,b,v):
        lo=int(v*a)
        rem=v*a-lo
        def score(i):
            return 1-Fraction(comb(t-i,k)-comb(a-i,k),den)
        return score(lo) if not rem else (1-rem)*score(lo)+rem*score(lo+1)
    return 1-high(n,p,1-q),high(p,n,q)

def outside(p,n,k):
    """Stream (multiplicity, old row, new row) hiding only budget k.
    Slots carry persistent integer identities. Passes have ids below p.
    """
    t=p+n
    assert p>0 and n>0 and 3<=k<=t
    a=0 if p>=2 else t-1
    both=[z for z in range(t) if z not in (a,1 if p>1 else 0,p)]
    # Reserve a pass and a failure, neither the moved slot.
    u=1 if p>1 else 0
    v=p
    assert len(both)==t-3 and set(both+[a,u,v])==set(range(t))
    for j in range(k-2):
        i=t-3-j
        x=(a,*both[:i],u,v,*both[i:])
        y=(a,*both[:i],v,u,*both[i:])
        if (k-3-j)%2:x,y=y,x
        mult=comb(k-3,j)
        yield mult,x,x[1:]+x[:1]
        yield mult,y[1:]+y[:1],y
