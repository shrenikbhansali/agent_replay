"""Entirely integer verification of results/confidence/five_full.json.

A table is a 10-bit integer with the low bit in each 2-bit row giving Y,
the higher X. Relative error is measured against max(1,sum Y). For upper
bounds enumerate every labeled table and run a supplied 3-round policy,
averaging over the initial random row permutation. For lower bounds use
an arbitrary fully sequential decision tree with individually labeled bits.
No symmetry or compressed state assumption is needed for this direction.
"""
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import factorial,prod
import json

PATH=Path(__file__).resolve().parents[1]/'results/confidence/five_full.json'
N=5
CODES=((2,),(3,),(2,3))
REWARD=((1,),(1,),(21,55))
# Joint case uses integer reward multipliers 21 and 55 divided by 5.
DREWARD=(1,1,5)


def table_info(word):
    cells=[(word>>(2*i))&3 for i in range(N)]
    counts=tuple(cells.count(i) for i in range(4))
    return ''.join(map(str,counts)),counts[1],max(1,counts[1]+counts[3])


INFO=[table_info(i) for i in range(4**N)]


def exact_lower(case,which,D):
    """Prior risk minimized by arbitrary adaptation and any real decoders."""
    levels=CODES[which]
    rewards=REWARD[which]
    pay=case['prior']
    assert len(pay)==len(levels) and sum(sum(v.values()) for v in pay)==D
    assert all(isinstance(x,int) and x>=0 for v in pay for x in v.values())
    # A weight over a histogram is split uniformly over all its labelings.
    # n! is a common denominator since each orbit has multinomial size.
    wt=[]
    for code,target,m in INFO:
        wt.append(tuple(v.get(code,0)*prod(factorial(int(k)) for k in code)*cost
                        for v,cost in zip(pay,rewards)))
    assert all(sum(z[i] for z in wt)==sum(v.values())*factorial(N)*rewards[i]
               for i,v in enumerate(pay))
    support=tuple(word for word,z in enumerate(wt) if sum(z))
    @lru_cache(None)
    def value(mask,seen):
        # All support tables compatible with this labeled partial transcript.
        matching=[i for i in support if (i & mask)==seen]
        if not matching:return 0
        if mask.bit_count()<N:
            # Repeating a bit is uninformative. The optimum can always spend n.
            result=None
            for j in range(2*N):
                bit=1<<j
                if mask&bit:continue
                cost=value(mask|bit,seen)+value(mask|bit,seen|bit)
                result=cost if result is None else min(result,cost)
            return result
        best=0
        for idx,num in enumerate(levels):
            # Sweep closed success intervals. Add starts before deleting ends.
            starts=Counter();ends=Counter()
            for i in matching:
                _,t,m=INFO[i]
                starts[8*t-num*m]+=wt[i][idx]
                ends[8*t+num*m]+=wt[i][idx]
            active=maximum=0
            for x in sorted(set(starts)|set(ends)):
                active+=starts[x]
                maximum=max(maximum,active)
                active-=ends[x]
            assert not active
            best+=sum(starts.values())-maximum
        return best
    risk=value(0,0)
    total=value.cache_info().currsize
    value.cache_clear()
    return F(risk,D*factorial(N)*DREWARD[which]),total


def binary_groups(mask,word):
    rows=[[] for i in range(9)]
    for i in range(N):
        asked=(mask>>(2*i))&3
        known=asked&((word>>(2*i))&3)
        if asked==3:group=4+known
        elif asked==2:group=2+known//2
        elif asked==1:group=known
        else:group=8
        rows[group].append(i)
    return rows,''.join(str(len(v)) for v in rows[:8])


def request(action,groups):
    counts=list(map(int,action))
    assert len(counts)==7 and sum(counts)>0
    need=[0]*N
    for q,g,bits in zip(counts[:4],groups[:4],(2,2,1,1)):
        assert q<=len(g)
        for row in g[:q]:need[row]=bits
    pos=0
    for q,bits in zip(counts[4:],(1,2,3)):
        assert pos+q<=len(groups[8])
        for row in groups[8][pos:pos+q]:need[row]=bits
        pos+=q
    return sum(v<<(2*i) for i,v in enumerate(need))


def exact_upper(case,which,D):
    """Averaging over labeled words verifies the uniform-permutation rule."""
    levels=CODES[which]
    assert tuple(case['numerators'])==levels
    assert len(case['answers'])==len(levels)
    for full in [case['masks'],*case['answers']]:
        for law in full.values():
            assert sum(law.values())==D and all(type(z)==int and z>=0 for z in law.values())
    counts=Counter()
    bad=[Counter() for _ in levels]
    for word,(h,t,m) in enumerate(INFO):
        counts[h]+=1
        branches=[(0,1,0)]
        total=0
        while branches:
            mask,chance,depth=branches.pop()
            groups,code=binary_groups(mask,word)
            if mask.bit_count()==N:
                mass=chance*D**(3-depth)
                total+=mass
                for idx,num in enumerate(levels):
                    decoder=case['answers'][idx][code]
                    bad[idx][h]+=mass*sum(prob for u,prob in decoder.items() if abs(int(u)-8*t)>num*m)
                continue
            assert depth<3
            for action,prob in case['masks'][str(depth)+code].items():
                delta=request(action,groups)
                assert not delta&mask and (mask|delta).bit_count()<=N
                branches.append((mask|delta,chance*prob,depth+1))
        assert total==D**3
    risks=[max(F(v[h],counts[h]*D**4) for h in counts) for v in bad]
    return max(a*b for a,b in zip(risks,REWARD[which]))/DREWARD[which],risks


def check():
    assert __debug__, 'Run without -O'
    witness=json.loads(PATH.read_text())
    D=witness['denom']
    assert type(D)==int and D>0 and len(witness['cases'])==3
    bands=[]
    for k,case in enumerate(witness['cases']):
        lo,nodes=exact_lower(case,k,D)
        hi,risks=exact_upper(case,k,D)
        print(k,lo,hi,nodes,float(lo),float(hi),list(map(float,risks)))
        assert lo<=hi and hi-lo<F(1,10**6)
        bands.append((lo,hi))
    # Divide by true single-tolerance risks instead of synthesis normalizers.
    norms=[F(5,21),F(1,11)]
    lower=bands[2][0]*min(v/b[1] for v,b in zip(norms,bands))
    upper=bands[2][1]*max(v/b[0] for v,b in zip(norms,bands))
    print('ratio',lower,upper,float(lower),float(upper))
    assert F(1170428,10**6)<lower<=upper<F(1170429,10**6)
    print('verified witness')


if __name__=='__main__':
    check()

