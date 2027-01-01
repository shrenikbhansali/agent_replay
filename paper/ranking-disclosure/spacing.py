"""Check the archived five-column certificates on the four Table 2 panels."""
from fractions import Fraction as Q
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rank2.reader import verify, cells, recommendation
from rank2.check_gaps import curve

E = ROOT/'rank2/evidence'
grids = {'powers': [2,4,8,16,32], 'uniform': [2,10,17,24,32], 'exchange': [2,5,10,20,30]}
common = set(range(2,33)).difference(*grids.values())
assert len(common) == 20
total = {name: set() for name in grids}
strong = {name: set() for name in grids}
resolved = set()
for tag in ['h7','h6','llama_gsm','llama_math']:
    mode = 'deployment' if tag.startswith('llama') else 'all'
    src = json.loads((E/'census'/f'{tag}_census.json').read_bytes())
    recorded = json.loads((E/'generators'/f'{tag}_certification.json').read_bytes())
    acc = [curve(src,j) for j in range(src['j'])]
    band = Q(str(src['bands']['fband'][0]))
    def above(k):
        ordered = sorted([a[k] for a in acc], reverse=True)
        return ordered[0]-ordered[1] > band
    measured = {k for k in common if above(k)}
    resolved.update((tag,k) for k in measured)
    print(tag, 'measured above band', len(measured))
    for name, indices in grids.items():
        compressed = (E/'readers'/f'{tag}_{mode}_{name}.json.gz').read_bytes()
        assert sha256(compressed).hexdigest() == recorded['panels'][tag][mode]['designs'][name]['proof']
        record = json.loads(gzip.decompress(compressed))
        t = record['table']
        assert t['n']==src['n'] and t['models']==src['models'] and t['indices']==indices
        bounds = verify(t, record['proof'])
        for j,v in enumerate(bounds):
            assert all(l<=acc[j][k]<=h for k,(l,h) in enumerate(v,2))
            assert all(l<=acc[j][k]<=h for k,(l,h) in cells(t,j).items())
        leads = {}
        for k in range(2,33):
            v = [row[k-2] for row in bounds]
            j = max(range(len(acc)),key=lambda j:acc[j][k])
            leads[k] = v[j][0]-max(h for i,(_,h) in enumerate(v) if i!=j)
            r = recommendation(v,t['models'])
            assert (leads[k]>0)==r['strict']
        strict = {k for k in common if leads[k]>0}
        clears = {k for k in common if leads[k]>band}
        assert clears<=measured
        strong[name].update((tag,k) for k in clears)
        total[name].update((tag,k) for k in strict)
        print(' ',name,'strict, within .1pp, strict among measured above band, guaranteed above band',
              len(strict),sum(leads[k]>=-Q(1,1000) for k in common),len(strict&measured),len(clears))
print('All panels, K =', sorted(common))
for name,a in total.items():
    print(name,len(a),'above-band subset',len(a & resolved),'of',len(resolved))
for name in ['powers','uniform']:
    gain = total['exchange'] - total[name]
    loss = total[name] - total['exchange']
    print('Design vs',name,'gains',len(gain),sorted(gain),'losses',len(loss),sorted(loss))
assert [len(v) for v in total.values()] == [54,70,75]
assert len(resolved)==45 and [len(v&resolved) for v in total.values()] == [29,45,45]
assert [len(v) for v in strong.values()] == [2,34,15]
assert total['uniform'] < total['exchange']
