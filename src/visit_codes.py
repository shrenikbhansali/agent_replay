"""Conditional codes for service with one visit per individual. Independent of any LM or dataset.

Histogram states count indistinguishable copies. A nonempty state has one branch
per distinct possibility for the next visit, including a branch for each tied type.
"""
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from math import factorial,prod,log2
MIX=tuple(Fraction(1,2**j)for j in range(11))+(Fraction(0),)

def histogram(items):
    return tuple(sorted(Counter(items).values()))
def advance(c,j):
    return tuple(sorted(x-int(i==j) for i,x in enumerate(c) if x>int(i==j)))
def space(c):
    return factorial(sum(c))//prod(factorial(x)for x in c)
@lru_cache(None)
def options(c):
    return Counter(advance(c,j)for j in range(len(c)))

@lru_cache(None)
def tail(c,k):
    """Maximum number of strings on which a fixed program has at most k imperfect visits."""
    if k<0:return 0
    if k>=sum(c) or len(c)<=1:return space(c)
    if k==0:return 1
    # In the hit branch the budget is unchanged. All other continuations have one less unit.
    base=sum(n*tail(a,k-1)for a,n in options(c).items())
    return base+max(tail(a,k)-tail(a,k-1)for a in options(c))

@lru_cache(None)
def mass(c,x):
    """Maximum sum over histories of x raised to the number of imperfect visits."""
    if not c:return 1
    if x==1:return space(c)
    if x==0:return 1
    assert 0<x<1
    child={a:mass(a,x)for a in options(c)}
    return x*sum(n*child[a]for a,n in options(c).items())+(1-x)*max(child.values())

@lru_cache(None)
def risk(c):
    """Minimum total imperfect visits over the entire source alphabet."""
    if not c:return 0
    return space(c)-max(map(space,options(c)))+sum(n*risk(a)for a,n in options(c).items())

def savings(c,k):
    """Kraft-valid ideal pointwise gain relative to a uniform code on the same strings."""
    assert 0<=k<=sum(c)
    q=sum(x**k/mass(c,x)for x in MIX)/len(MIX)
    return log2(q*space(c))

def converse(c,cost):
    """A dual feasible value via 1/64-bit grid up to 16, suited to short populations."""
    if cost<=0:return log2(space(c)),float('inf')
    if cost>=risk(c)/space(c):return 0.,0.
    # Evaluate in floating point. Only the empirical distortion uses a grid search.
    terms=[(0.,0.)]
    for j in range(1,1025):
        a=j/64
        z=mass(c,2.**(-a))
        terms.append((log2(space(c)/z)-a*cost,a))
    return max(terms)

