"""Independently check strict alternative winners and realize IFEval with shared slots.

Run after paper/ranking-proof/sharp.py, which checks the input certificates. This
file uses the existing witnesses directly. No optimization, sampling or fitting.
"""
from fractions import Fraction as Q
from itertools import accumulate
from math import comb, floor
from pathlib import Path
import gzip
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from rank2.check_gaps import records, curve, MATERIAL


def realized(profiles):
    totals = [list(accumulate(row, initial=Q(0))) for row in profiles]
    assert len({t[-1] for t in totals})==1
    breaks = sorted({Q(0),Q(1)}|{(-x)%1 for t in totals for x in t})
    recovered = [[Q(0)]*len(v) for v in profiles]
    for a,b in zip(breaks,breaks[1:]):
        count = set()
        for row,t in zip(recovered,totals):
            f = [floor(z+a) for z in t]
            bits = [h-l for l,h in zip(f,f[1:])]
            assert set(bits)<={0,1}
            count.add(sum(bits))
            for i,bit in enumerate(bits):
                if bit:
                    row[i] += b-a
        assert len(count)==1
    assert recovered==profiles
    return len(breaks)-1


def accuracy(x,k):
    t = len(x)
    return sum(v*comb(t-i-1,k-1) for i,v in enumerate(x))/comb(t,k)


def endpoint(row,k,high):
    p = row['proofs'][str(k)][int(high)]['profile']
    d,v = row['profiles'][p]
    return [Q(int(r),int(d)) for r in v]


def main():
    data = json.loads(gzip.decompress(MATERIAL.read_bytes()))
    alt_count = 0
    mix = Q(1,10**7)
    for tag,_,panel in records():
        t,n = panel['t'],panel['j']
        proofs = data[tag]['powers']
        powers = [2**j for j in range(1,t.bit_length())]
        u = [curve(panel,i) for i in range(n)]
        for k in sorted(set(range(2,t+1))-set(powers)):
            j = max(range(n),key=lambda i:u[i][k])
            lo,hi = zip(*[[Q(x) for x in p['bounds'][str(k)]] for p in proofs])
            h = max((i for i in range(n) if i!=j),key=hi.__getitem__)
            if hi[h]<=lo[j]:
                continue
            alt_count += 1
            # Draw every profile slightly toward the actual one to avoid
            # midpoints that round in the wrong direction under ties to even.
            candidate = [(1-mix)*(hi[i] if i==h else lo[i])+mix*u[i][k] for i in range(n)]
            assert candidate[h]>max(x for i,x in enumerate(candidate) if i!=h)
            if (tag,k)==('ppe_ifeval',25):
                old = [[Q(int(x),int(panel['exact_den'])) for x in v] for v in panel['exact_num']]
                new = [[mix*x+(1-mix)*y for x,y in zip(old[i],endpoint(p,k,i==h))]
                       for i,p in enumerate(proofs)]
                for i in range(n):
                    assert accuracy(new[i],k)==candidate[i]
                    assert accuracy(new[i],1)==u[i][1]
                    for s in powers:
                        assert round(10000*accuracy(new[i],s))==round(10000*u[i][s])
                support = realized(old+new)
                assert candidate[h]-candidate[j]>Q(713,10000)
                print(tag,k,'weighted row types at most',support,
                      'winner switches',j,h,'gap (pp)',float(100*(candidate[h]-candidate[j])))
    assert alt_count==264
    print('Verified a strict alternative winner in each of the 264 cases.')


if __name__=='__main__':
    assert __debug__
    main()
