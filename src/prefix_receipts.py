"""Expected numbers of edits for a public set of anonymous token sequences.

An editor confirms or replaces each proposed token. With a finite suggestion menu,
the ideal policy uses decreasing counts among the remaining compatible sequences.
The output lists exact rational expectations for every number of remaining copies.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from fractions import Fraction
from itertools import combinations
from math import comb

COSTS=('edits','miss5','reject5','rank')
def table(rows):
    rows=[tuple(row)for row in rows]
    assert len(rows)==len(set(rows))and rows and all(rows)
    answers=defaultdict(Counter)
    for row in rows:
        for j,key in enumerate(row):
            answers[row[:j]][key]+=1
    assert not any(r in answers for r in rows),'Include EOS in every sequence'
    return answers

def identify(rows):
    nodes=table(rows)
    return [next(j for j in range(1,len(y)+1)if nodes[tuple(y[:j-1])][y[j-1]]==1)for y in rows]
def bill(k):
    """Loss summed over one layer of a sorted histogram with k nonzero counts."""
    return max(k-1,0),max(k-5,0),k*(k-1)//2-max(k-5,0)*max(k-6,0)//2,k*(k-1)//2

def direct(counts):
    return tuple(sum(min(i,limit)*c for i,c in enumerate(sorted(counts,reverse=True)))if limit!=0
                 else sum(sorted(counts,reverse=True)[5:])for limit in (1,0,5,sum(counts)))

def direct_sum(rows):
    vals=[0]*len(COSTS)
    for d in table(rows).values():
        if len(d)>1:
            charges=direct(list(d.values()))
            for j,u in enumerate(charges):vals[j]+=u
    return tuple(vals)

@lru_cache(None)
def at_node(n,children):
    """Count contributions over all subsets of m sequences, for m=1,...,n."""
    assert 1<=sum(children)<=n and len(children)>=2
    outside=n-sum(children)
    data=[[0]*len(COSTS)for m in range(n+1)]
    # Above the second-highest count at most one token remains, yielding no charge.
    for layer in range(1,sorted(children)[-2]+1):
        groups={(j,0):comb(outside,j)for j in range(outside+1)}
        for count in children:
            ways=defaultdict(int)
            for (j,k),copies in groups.items():
                for r in range(count+1):ways[j+r,k+int(r>=layer)]+=copies*comb(count,r)
            groups=ways
        assert sum(groups.values())==1<<n
        for (m,k),copies in groups.items():
            for a,c in enumerate(bill(k)):data[m][a]+=copies*c
    return tuple(map(tuple,data))

def optimum(rows):
    n=len(rows)
    by=Counter(tuple(sorted(d.values()))for d in table(rows).values()if len(d)>1)
    raw=[[0]*len(COSTS) for _ in range(n+1)]
    for counts,times in by.items():
        for m,charges in enumerate(at_node(n,counts)):
            for j,z in enumerate(charges):raw[m][j]+=times*z
    assert tuple(raw[n])==direct_sum(rows)
    return {m:dict(zip(COSTS,[Fraction(y,comb(n,m)*m)for y in raw[m]]))for m in range(1,n+1)}
def cost(rows):
    out=optimum(rows)
    return {k:sum(v[k]for v in out.values())/len(rows)for k in COSTS}

def checks():
    cases=[[[0]],[[0,1,2],[0,1,3]],[[0,1],[0,2],[1,1],[2,1]],[[0,1],[1,1],[1,2],[1,3],[1,4],[1,5],[1,6]]]
    import random
    rng=random.Random(221)
    for i in range(28):
        cases.append([[(v>>5)&7,(v>>2)&7,v&3,9]for v in rng.sample(range(256),3+i%7)])
    for rows in cases:
        v=optimum(rows)
        for m in range(1,len(rows)+1):
            total=list(map(sum,zip(*(direct_sum(x)for x in combinations(rows,m)))))
            assert [Fraction(a,m*comb(len(rows),m))for a in total]==list(v[m].values())
    for n in range(1,33):
        rows=[[i,99] for i in range(n)]
        assert cost(rows)['edits']==sum(Fraction(k-1,k)for k in range(1,n+1))/n
        assert cost(rows)['rank']==Fraction(n-1,4)
        assert identify(rows)==[1]*n
    return len(cases)
if __name__=='__main__':print('verified all subsets',checks())

