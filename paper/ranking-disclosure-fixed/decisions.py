"""Replay deterministic decisions on stored summaries, without sampling.

From the repository root run python3 -B paper/ranking-disclosure/decisions.py.
The printed table is the same as the short report in the census. Bounds, scores and the paired
half-width are archived. The separate sharp.py checks dual feasibility and
attainment. This file uses rational comparisons and never simulates new data.
"""
from collections import Counter
from fractions import Fraction as Q
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rank2.check_gaps import MATERIAL, records, curve


def unique_top(values):
    top = max(values)
    assert values.count(top) == 1
    return values.index(top)


def compare_pair(left, right, a, k, i, j):
    """Signs of interpolated i minus j, in K or log K, between a and 2a."""
    d, e = left[i]-left[j], right[i]-right[j]
    linear = d*(2*a-k) + e*(k-a)
    # d+(e-d) log2(k/a) has the sign of 2^d (k/a)^(e-d) - 1.
    logarithmic = Q(2)**d * Q(k,a)**(e-d) - 1
    return linear, logarithmic


def main():
    assert __debug__
    proofs = json.loads(gzip.decompress(MATERIAL.read_bytes()))
    stats = Counter()
    margins = []
    for tag, _, panel in records():
        n, t = panel['j'], panel['t']
        actual = [curve(panel,i) for i in range(n)]
        columns = {s:[round(10000*x[s]) for x in actual]
                   for s in range(2,t+1) if s&(s-1)==0}
        certs = proofs[tag]['powers']
        assert len(certs)==n
        for i, cert in enumerate(certs):
            assert cert['t']==t
            assert tuple(map(Q,cert['span']['1']))==(actual[i][1],)*2
            for s, column in columns.items():
                center = Q(column[i],10000)
                assert tuple(map(Q,cert['span'][str(s)]))==(center-Q(1,20000),center+Q(1,20000))
        for k in range(2,t+1):
            if k in columns:
                continue
            a = 2**(k.bit_length()-1)
            assert a<k<2*a and 2*a in columns
            guess = unique_top([lo*(2*a-k)+hi*(k-a)
                                for lo,hi in zip(columns[a],columns[2*a])])
            # Check both interpolants directly against each rival.
            for i in range(n):
                if i!=guess:
                    assert min(compare_pair(columns[a],columns[2*a],a,k,guess,i))>0
            spans = [tuple(map(Q,c['bounds'][str(k)])) for c in certs]
            guarantee = spans[guess][0]-max(hi for j,(_,hi) in enumerate(spans) if j!=guess)
            assert guarantee!=0
            values = [v[k] for v in actual]
            winner = unique_top(values)
            runner = max(v for i,v in enumerate(values) if i!=winner)
            assert guess==winner
            b = Q(str(panel['bands']['fband'][0]))
            margin = values[winner]-runner
            estimated = [round(10000*v) for v in values]
            ask = unique_top(estimated)
            assert ask==winner
            rounded_gap = estimated[ask]-max(x for i,x in enumerate(estimated) if i!=ask)
            # One unit = 0.01 pp. A gap greater than one unit remains
            # positive after allowing half a unit of rounding on each side.
            assert rounded_gap>1
            margins.append((margin,rounded_gap,tag,k))
            assert all(lo<=v<=hi for (lo,hi),v in zip(spans,values))
            # Certify the interpolated choice or read this one missing column.
            # The choice uses only the short report and (when needed) that column.
            for criterion, passed in [('strict',guarantee>0),('tolerance',guarantee>=-Q(1,1000))]:
                chosen = guess if passed else ask
                assert chosen==winner
                stats[criterion+'_requests'] += int(not passed)
                stats[criterion+'_requests_above_band'] += int(not passed and margin>b)
            # Use absolute distance in K, the smaller size in a
            # distance tie and then alphabetical model ID in a score tie.
            near = columns[a if k-a<=2*a-k else 2*a]
            nearest = min(range(n),key=lambda j:(-near[j],panel['models'][j]))
            stats['nearest_wrong'] += int(nearest!=winner)
            stats['nearest_excludes_winner'] += int(near[winner]<max(near))
            stats['total'] += 1
            leaders = [{i for i,v in enumerate(columns[s]) if v==max(columns[s])} for s in [a,2*a]]
            stats["disjoint"] += int(not leaders[0].intersection(leaders[1]))
            stats['g_above_band'] += int(margin>b)
            stats['guarantee_above_band'] += int(guarantee>b)
    print('Counts',dict(stats))
    print('Smallest lead in pp, rounded gap in 0.01 pp, panel, K',
          float(100*min(margins)[0]),*min(margins)[1:])
    print('Minimum rounded lead in hundredths of a pp', min(row[1] for row in margins))
    assert stats['tolerance_requests']==260 and stats['tolerance_requests_above_band']==20
    assert stats['guarantee_above_band']==2 and min(row[1] for row in margins)==6
    assert stats['nearest_wrong']==stats['nearest_excludes_winner']==3
    assert stats["disjoint"]==7
    assert stats['total']==515 and stats['strict_requests']==264
    assert stats['g_above_band']==58 and stats['strict_requests_above_band']==20


if __name__=='__main__':
    main()
