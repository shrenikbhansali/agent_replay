"""Verify the retrospective paired comparison offline with exact rational bounds.

Run python3 -B -m rank2.check_gaps from the extracted verification archive.
No sampling, fitting or optimization is performed. The prompt-band widths
are saved statistics. The exact checks begin with aggregate rank means.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import comb
from pathlib import Path
import gzip
import json
import sys

from rank2.shape import verify

ROOT = Path(__file__).resolve().parents[1]
E = ROOT/'rank2/evidence'
MATERIAL = E/'reporting'/'gap_witnesses.json.gz'
DESIGN = (2, 5, 10, 20, 30)


def records():
    for path in sorted((E/'shape').glob('*_shape.json')):
        tag = path.stem.removesuffix('_shape')
        source = E/'census'/(tag+'_census.json')
        stats = json.loads(path.read_bytes())
        panel = json.loads(source.read_bytes())
        assert stats['source'] == sha256(source.read_bytes()).hexdigest()
        yield tag, stats, panel


def gather():
    """One-time extraction of already computed anonymous numeric certificates."""
    out = {}
    for tag, stats, panel in records():
        out[tag] = {}
        for case in (['powers', 'exchange'] if panel['t'] == 32 else ['powers']):
            path = ROOT/'.bench/rank2'/str(stats['job'])/(tag+'_'+case+'.json.gz')
            compressed = path.read_bytes()
            assert sha256(compressed).hexdigest() == stats['records'][case]['sha']
            out[tag][case] = [d['shapes']['box'] for d in json.loads(gzip.decompress(compressed))]
    payload = json.dumps(out, sort_keys=True, separators=(',', ':')).encode()
    assert not any(s in payload for s in (b'@', b'/storage/', b'/home/', b'.bench/', b'prompt'))
    with MATERIAL.open('xb') as dest:
        dest.write(gzip.compress(payload, mtime=0))


def curve(panel, index):
    t = panel['t']
    x = [Q(int(v), int(panel['exact_den'])) for v in panel['exact_num'][index]]
    return {k:sum(d*comb(t-i-1, k-1) for i,d in enumerate(x))/comb(t,k) for k in range(1,t+1)}


def main():
    proofs = json.loads(gzip.decompress(MATERIAL.read_bytes()))
    endpoints = 0
    overall = [0]*4
    common = [0]*6
    identities = set()
    for tag, stats, panel in records():
        t, n = panel['t'], panel['j']
        power = tuple(2**i for i in range(1, t.bit_length()))
        exact = [curve(panel, i) for i in range(n)]
        band = Q(str(panel['bands']['fband'][0]))
        bounds = {}
        for name, columns in [('powers', power)]+([('exchange', DESIGN)] if t == 32 else []):
            all_rows = proofs[tag][name]
            props = stats['records'][name]['rows']
            assert len(all_rows) == n == len(props)
            intervals = []
            for i, cert in enumerate(all_rows):
                values = exact[i]
                assert list(map(float,values.values())) == panel['utility'][i]
                assert props[i]['model'] == panel['models'][i]
                span = {1:(values[1],values[1])}
                for k in columns:
                    center = Q(round(10000*values[k]),10000)
                    span[k] = (center-Q(1,20000),center+Q(1,20000))
                verified = verify(t, span, None, cert)
                assert set(verified)==set(range(2,t+1))
                for k,(lo,hi) in verified.items():
                    row = props[i]['shapes']['box']
                    assert lo <= values[k] <= hi
                    assert (float(lo),float(hi)) == (row['lo'][k-2],row['hi'][k-2])
                    endpoints += 2
                intervals.append(verified)
            bounds[name] = intervals
        for k in sorted(set(range(2,t+1))-set(power)):
            order = sorted(range(n),key=lambda j:-exact[j][k])
            j,c = order[:2]
            gap = exact[j][k]-exact[c][k]
            def lead(group):
                return group[j][k][0]-max(group[h][k][1] for h in order[1:])
            low = lead(bounds['powers'])
            overall[2*int(low>0)+int(gap>band)] += 1
            if gap>band and low<=0:
                identities.add((tag,k))
            if t==32 and k not in DESIGN:
                other = lead(bounds['exchange'])
                assert gap<=band or other>0
                inc = [1,gap>band,low>0,other>0,low>band,other>band]
                common = [p+q for p,q in zip(common,inc)]
        del proofs[tag]
    assert not proofs
    assert identities == {(name,k) for name in ('h6','h7') for k in range(20,30)}
    assert overall == [244,20,213,38] and common == [242,51,138,193,2,15]
    print('PASS.', endpoints, 'rational endpoints. Omission counts', overall, 'and common grids', common)


if __name__ == '__main__':
    if sys.argv[1:]==['--gather']:
        gather()
    else:
        assert not sys.argv[1:] and __debug__
        main()
