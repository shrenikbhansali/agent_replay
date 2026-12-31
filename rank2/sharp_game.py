"""Exact finite design and minimax checks. Standard library only, no optimizer.

python3 -B -m rank2.sharp_game
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import comb

# Row-major affine planes. The final 4 positions are c,d,e,f in every plane.
FOUR = ('01234576b89a', '01482596b37a', '024a1597b368', '067912b4a385')
SEVEN = ('01234a68795b', '267a04b89135', '02451a68937b', '124708b6a359',
         '036714ba9285', '04691b57823a', '236b04a87195')
NAMES=tuple(range(16))
PAIRS=tuple(combinations(NAMES,2))

def parse(s):
    p=tuple(int(v,16) for v in s+'cdef')
    assert tuple(sorted(p))==NAMES
    return [p[i:i+4] for i in range(0,16,4)]

def layout(s):
    a=parse(s)
    a0,a1,a2,a3=a
    groups=list(a)
    # Multiplication by the primitive element of GF(4) in polynomial basis.
    for m in range(4):
        d=(0,2,3,1)[m]
        for b in range(4):
            groups.append((a0[b],a1[b^m],a2[b^d],a3[b^m^d]))
    for i in range(0,20,4):
        assert sorted(sum(groups[i:i+4],()))==list(NAMES)
    assert Counter(p for g in groups for p in combinations(sorted(g),2))==Counter(PAIRS)
    assert sum(any(x<12 for x in g) for g in groups)==19
    return groups

def orders(s,rotate):
    g=parse(s)
    if not rotate:
        yield g[0]+g[3]+g[1]+g[2]
        return
    for i in range(3):
        for j in range(4):
            a,b,c,d=[x[j:]+x[:j] for x in (g[i],g[3],g[(i+1)%3],g[(i+2)%3])]
            yield a+b+c+d
            yield a[::-1]+b[::-1]+d[::-1]+c[::-1]

def verify(field,rotate):
    records=[]
    for j,name in enumerate(field):
        wins=Counter();ranks=Counter()
        for o in orders(name,rotate):
            assert sorted(o)==list(NAMES)
            assert tuple(int(v<12) for v in o)==(1,)*4+(0,)*4+(1,)*8
            for left,right in PAIRS:wins[left,right]+=int(o.index(left)<o.index(right))
            ranks.update((v,r) for r,v in enumerate(o))
            for i,d in enumerate(field):
                groups=layout(d)
                hits=Counter(len(set(o[:4])&set(g)) for g in groups)
                if i==j:assert hits==Counter({0:3,1:16,4:1})
                else:assert hits==Counter({0:6,1:8,2:6})
                total=sum(min(g,key=o.index)<12 for g in groups)
                assert total==(19 if i==j else 14)
        records.append((wins,ranks))
    if rotate:assert all(r==records[0] for r in records)
    for J in range(2,len(field)+1):
        # The first five ranks win at least 5,4,3,2,1 of 20 groups respectively.
        diameter=1-sum(F(5-i,20) for i in range(5))
        assert diameter==F(1,4)
        value=diameter*(1-F(1,J))
        gains=[[F((i!=j)*5,20) for j in range(J)] for i in range(J)]
        assert max(sum(row)/J for row in gains)==value==min(sum(col)/J for col in zip(*gains))
        print('PASS',len(field),J,'value',value,'fraction of unit grade')

if __name__=='__main__':
    verify(FOUR,True)
    verify(SEVEN,False)
