"""Sufficient tests using the archived endpoints and exact pass histogram proportions.

No monotonicity assumed. Conditional on the histogram, every profile majorized
by c_i = P(number of passes >= i) is a mixture of permutations of c. Each
permutation works on every row with that pass count by permuting a sorted
binary grade vector. Judges may randomize their permutations independently
conditional on the same rows. Clear common rational denominators for strict
finite rankings. Multiplicities may change, proportions cannot.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import accumulate
from math import lcm
from shared import records, curve, endpoint, MATERIAL, json, gzip


def slack(x,c):
    """Integer prefix slack in the sorted majorization inequalities."""
    d=lcm(*(v.denominator for v in x+c))
    def scaled(v):
        return v.numerator*(d//v.denominator)
    excess=[scaled(v)-a for v,a in zip(c,sorted(map(scaled,x),reverse=True))]
    partial=list(accumulate(excess))
    assert partial.pop()==0
    return d,partial


def weight(actual,c,other):
    """A feasible fraction of other from subadditivity of the top-i sums."""
    q,gap=actual
    p,test=slack(other,c)
    u,v=1,1
    for a,b in zip(gap,test):
        if b<0:
            x,y=a*p,a*p-q*b
            if x*v<u*y:
                u,v=x,y
    return Q(u,v)


def main():
    proofs=json.loads(gzip.decompress(MATERIAL.read_bytes()))
    total=Counter()
    panels=0
    for tag,_,panel in records():
        t,n=panel['t'],panel['j']
        hist=panel['class_counts']
        assert sum(hist)==panel['n'] and len(hist)==t+1
        c=[Q(sum(hist[i:]),sum(hist)) for i in range(1,t+1)]
        base=[[Q(int(x),int(panel['exact_den'])) for x in row] for row in panel['exact_num']]
        slacks=[slack(x,c) for x in base]
        assert all(min(gaps)>=0 for _,gaps in slacks)
        u=[curve(panel,j) for j in range(n)]
        certs=proofs[tag]['powers']
        count=Counter()
        for k in range(2,t+1):
            if not k&(k-1):
                continue
            winner=max(range(n),key=lambda j:u[j][k])
            limits=[tuple(map(Q,p['bounds'][str(k)])) for p in certs]
            def lower_cost(lim):
                return min(max(hi for j,(_,hi) in enumerate(lim) if j!=i)-v[0] for i,v in enumerate(lim))
            unconstrained=lower_cost(limits)
            if unconstrained<=0:
                continue
            feasible=[]
            for i,p in enumerate(certs):
                span=[]
                for high in (0,1):
                    x=endpoint(p,k,high)
                    w=weight(slacks[i],c,x)*Q(9999999,10000000)
                    # Use a strictly positive weight on the historical profile
                    # for consistent ties-to-even. Check each mixed profile.
                    mixed=[(1-w)*a+w*b for a,b in zip(base[i],x)]
                    assert min(slack(mixed,c)[1])>=0
                    span.append((1-w)*u[i][k]+w*limits[i][high])
                feasible.append(span)
            loss=lower_cost(feasible)
            assert loss<=unconstrained
            count.update(open=1,above=unconstrained>Q(1,100),survives=loss>0,
                         costly=loss>Q(1,100),declared=u[winner][k]-max(u[i][k] for i in range(n) if i!=winner)>Q(str(panel['bands']['fband'][0])) and loss>0)
        total.update(count)
        panels+=int(count['survives']>0)
        print(tag,dict(count))
    assert total['open']==264 and total['above']==183
    assert total['survives']==51 and total['costly']==22 and panels==4 and total['declared']==0
    print('Total',dict(total),'panels with ambiguity',panels)

if __name__=='__main__':
    assert __debug__
    main()
