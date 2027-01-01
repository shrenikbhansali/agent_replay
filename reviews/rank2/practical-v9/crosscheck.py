"""Independent rational replay of the histogram totals in note.pdf.

Calculate an upper bound by summing the top m residual coefficients for
each row type. Use integer degree inequalities to check realizability.
No import of the optimizer, histogram_check.py or its helper functions.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import accumulate
from math import comb,lcm
from pathlib import Path
import gzip
import json

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/'rank2/evidence'


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    assert __debug__
    saved=read(DATA/'reporting/gap_witnesses.json.gz')
    extra=read(HERE/'histogram_proofs.json.gz')
    assert set(saved)==set(extra) and len(saved)==16
    assert sum(map(len,extra.values()))==412
    total=Counter()
    for tag,row in saved.items():
        info=json.loads((DATA/'census'/(tag+'_census.json')).read_bytes())
        hist=info['class_counts']
        j,n,t=info['j'],info['n'],info['t']
        grid=[s for s in range(2,t+1) if s&(s-1)==0]
        archival=[[Q(int(v),int(info['exact_den'])) for v in x] for x in info['exact_num']]
        den=[1]+[comb(t,s) for s in range(1,t+1)]
        weights={s:[comb(t-i-1,s-1) for i in range(t)] for s in range(1,t+1)}
        def score(x,s):
            return sum(a*b for a,b in zip(x,weights[s],strict=True))/den[s]
        observed=[{s:score(x,s) for s in weights} for x in archival]
        b=Q(str(info['bands']['fband'][0]))
        printed=[{s:round(v[s]*10000) for s in grid} for v in observed]
        pools=extra[tag]
        # Realize all supplied profiles with the same finite multiple of n
        # rows. Gale-Ryser for the rank degrees and replicated row degrees.
        rep=lcm(n,int(info['exact_den']),*(z[1][0] for z in pools.values()))//n
        def accept(i,x):
            degrees=[v*n*rep for v in x]
            assert len(degrees)==t and all(v.denominator==1 and v>=0 for v in degrees)
            assert sum(degrees)==rep*sum(m*h for m,h in enumerate(hist))
            for r,z in enumerate(accumulate(sorted(degrees,reverse=True)),1):
                assert z<=rep*sum(min(m,r)*h for m,h in enumerate(hist))
            assert printed[i]=={s:round(10000*score(x,s)) for s in grid}
        for i,x in enumerate(archival):
            accept(i,x)
        used=set()
        for k in set(range(2,t+1))-set(grid):
            order=sorted(range(j),key=lambda i:observed[i][k],reverse=True)
            first=order[0]
            g=observed[first][k]-observed[order[1]][k]
            assert g>0
            inner,outer={},{}
            for i,proof in enumerate(row['powers']):
                for d in (-1,1):
                    key=f'{i},{k},{d}'
                    if key in pools:
                        mult,(div,numer)=pools[key]
                        used.add(key)
                        x=[Q(v,div) for v in numer]
                        accept(i,x)
                    else:
                        x=archival[i]
                        coeffs=proof['proofs'][str(k)][int(d>0)]['coef']
                        mult=[round(Q(coeffs.get(str(s),0))*10**9) for s in grid]
                    co={s:Q(v,10**9) for s,v in zip(grid,mult,strict=True)}
                    price=sum(a*Q(printed[i][s],10000)+abs(a)/20000 for s,a in co.items())
                    residual=[d*Q(z,den[k])-sum(a*Q(weights[s][l],den[s]) for s,a in co.items())
                              for l,z in enumerate(weights[k])]
                    top=[0]+list(accumulate(sorted(residual,reverse=True)))
                    outer[i,d]=price+sum(h*r for h,r in zip(hist,top,strict=True))/n
                    inner[i,d]=d*score(x,k)
                    assert outer[i,d]>=max(inner[i,d],d*observed[i][k])
            def gaps(v):
                return [-(v[i,-1]+max(v[h,1] for h in range(j) if h!=i)) for i in range(j)]
            lo,hi=gaps(outer),gaps(inner)
            # For each threshold prove the same classification from both sides.
            for z in [0,b,-Q(1,100)]:
                assert max(lo)>z or max(hi)<z
            assert (max(lo)>0)==(lo[first]>0)
            if max(lo)<0:
                # Some alternative can strictly outrank the archived winner.
                assert hi[first]<0
            focus=tag in ('h6','h7') and 20<=k<=29
            if focus:
                assert lo[first]>Q(1156,100000) and g>b
            total.update(omitted=1,forced=max(lo)>0,open=max(hi)<0,one=max(hi)<-Q(1,100),
                         above=g>b,above_forced=g>b and max(lo)>0,strong=max(lo)>b,
                         focus=focus,focus_strong=focus and max(lo)>b)
        assert used==set(pools)
    assert total==Counter(omitted=515,forced=377,open=138,one=80,above=58,above_forced=58,
                          strong=15,focus=20,focus_strong=2)
    print('Independent proof check passed.',dict(total))


if __name__=='__main__':
    main()
