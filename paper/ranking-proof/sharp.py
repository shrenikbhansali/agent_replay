"""Check the sharp-loss counts and both interpolation rules from the stored tables."""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import gzip
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rank2.check_gaps import records, curve, DESIGN, MATERIAL
from rank2.shape import verify


def check_order(u, j, k):
    """Compare the actual winner with each rival at k, with integer arithmetic."""
    a = 2**(k.bit_length()-1)
    assert a < k < 2*a
    for i in range(len(u)):
        if i == j:
            continue
        d, e = [round(10000*u[j][s])-round(10000*u[i][s]) for s in [a,2*a]]
        assert d*(2*a-k)+e*(k-a)>0
        # d+(e-d)*log2(k/a)>0 iff 2**d * (k/a)**(e-d) > 1.
        assert Q(2)**d * Q(k,a)**(e-d)>1


def audit(full=False):
    counters = {r:Counter() for r in ('all','powers','exchange')}
    proofs = json.loads(gzip.decompress(MATERIAL.read_bytes())) if full else None
    worst = []
    for tag, stats, panel in records():
        t, n = panel['t'], panel['j']
        u = [curve(panel,i) for i in range(n)]
        assert all(row[1]==u[0][1] for row in u)
        powers = [2**i for i in range(1,t.bit_length())]
        for name, grid in [('powers', powers)]+([('exchange',DESIGN)] if t==32 else []):
            bounds = []
            for i,row in enumerate(stats['records'][name]['rows']):
                assert row['model']==panel['models'][i]
                if full:
                    # Verify attainability as well as the dual bounds for each profile.
                    span = {1:(u[i][1],u[i][1])}
                    for s in grid:
                        v = Q(round(10000*u[i][s]),10000)
                        span[s] = v-Q(1,20000),v+Q(1,20000)
                        assert span[s][0]<=u[i][s]<=span[s][1]
                    item = verify(t,span,None,proofs[tag][name][i])
                else:
                    box = row['shapes']['box']
                    item = dict(enumerate(zip(box['lo'],box['hi']),2))
                bounds.append(item)
            for k in range(2,t+1):
                if k in grid or k in powers:
                    continue
                j = max(range(n),key=lambda i:u[i][k])
                if name=='powers':
                    check_order(u,j,k)
                assert all(bounds[i][k][0]<=u[i][k]<=bounds[i][k][1] for i in range(n))
                assert all(u[j][k]>u[i][k] for i in range(n) if i!=j)
                costs = [max(bounds[h][k][1] for h in range(n) if h!=i)-bounds[i][k][0] for i in range(n)]
                loss = min(costs)
                if (tag,k,name)==('ppe_ifeval',25,'powers'):
                    assert j==11 and [panel['models'][i] for i in [j,10]]==['internlm2-7b-reward','internlm2-20b-reward']
                    assert max((i for i in range(n) if i!=j),key=lambda i:u[i][k])==10
                    values=[u[j][k]-u[10][k],bounds[j][k][0],bounds[10][k][1]]
                    assert [round(10000*x) for x in values]==[88,6106,6820]
                if name=='powers':
                    worst.append((loss,tag,k,j))
                # Distances to all relevant boundaries. The fast PDF audit reuses
                # archived decimal endpoints, the full checker uses fractions.
                for threshold in (0,Q(1,1000),Q(1,100)):
                    assert abs(loss-threshold)>1.e-10
                if loss>0:
                    assert costs[j]>0
                else:
                    assert costs[j]<0
                keys = ['all'] if name=='powers' else []
                if t==32 and k not in DESIGN:
                    keys.append(name)
                for key in keys:
                    counters[key].update(n=1,ambiguous=int(loss>0),tenth=int(loss>Q(1,1000)),one=int(loss>Q(1,100)))
    assert counters==dict(all=dict(n=515,ambiguous=264,tenth=260,one=183),
                          powers=dict(n=242,ambiguous=104,tenth=103,one=74),
                          exchange=dict(n=242,ambiguous=49,tenth=46,one=21))
    loss,tag,k,j = max(worst)
    assert (tag,k)==('ppe_ifeval',25) and round(10**7*loss)==713896
    return counters


if __name__=='__main__':
    assert __debug__
    print(audit(True))
    print('PASS. Both interpolation rules chose the unique winner at every omission.')
