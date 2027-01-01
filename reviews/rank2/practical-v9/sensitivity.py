"""Aggregate the precomputed variation-cap scenario on the V9 omitted sizes.

This uses the supplementary observed-variation cap for each judge, which
depends on the undisclosed full ranking. It is a sensitivity calculation
with extra information. No LP, bootstrap or new data collection is run.
"""
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from rank2.check_gaps import records,curve
from rank2.shape import variation


def main():
    assert __debug__
    receipts={}
    for file in (ROOT/'rank2/evidence/shape').glob('*_audit.json'):
        receipts.update(json.loads(file.read_bytes())['records'])
    totals=Counter()
    for tag,doc,p in records():
        src=ROOT/'rank2/evidence/shape'/(tag+'_shape.json')
        assert sha256(src.read_bytes()).hexdigest()==receipts[tag]['sha']
        powers = doc['records']['powers']['rows']
        # Two archived solver revisions. The stored proofs, not the solver,
        # were independently checked when these summaries were promoted.
        assert doc['shape'] in ('b3e33fb8f56a4f35aaa60459206ae60f3dc1b5ddd75468ceeb279f8b777f3472',
                                'aabad4226fa28fb5e0d1da53cc90b6e56d7574c89622db77bca13dbaf8f1a2b0')
        assert doc['code']==sha256((ROOT/'rank2/shape_study.py').read_bytes()).hexdigest()
        assert [r['model'] for r in powers]==p['models']
        for j,row in enumerate(powers):
            x = [Q(int(v),int(p['exact_den'])) for v in p['exact_num'][j]]
            assert Q(row['variation'])==variation(x)
            for name in ('box','actual'):
                bound=row['shapes'][name]
                assert bound['contains_profile'] and bound['covers'] and bound['compatible']
            totals['profiles']+=1
            totals['within_010']+=variation(x)<=Q(1,10)
        counts=Counter()
        band=Q(str(p['bands']['fband'][0]))
        u=[curve(p,i) for i in range(p['j'])]
        for k in range(2,p['t']+1):
            if not k&(k-1):
                continue
            counts['n']+=1
            order=sorted(range(len(powers)),key=lambda i:-u[i][k])
            top=order[0]
            g=u[top][k]-u[order[1]][k]
            assert g>0
            def lower(name):
                v = [r['shapes'][name] for r in powers]
                for i,z in enumerate(v):
                    assert z['lo'][k-2]<=float(u[i][k])<=z['hi'][k-2]
                return v[top]['lo'][k-2]-max(v[h]['hi'][k-2] for h in order[1:])
            l,cap=lower('box'),lower('actual')
            assert l<=cap+1.e-10
            assert all(abs(v-d)>1.e-10 for v in (l,cap) for d in (0.,float(band)))
            assert abs(g-band)>Q(1,10**10)
            counts.update(strict=l>0, capped=cap>0, additional=cap>0>l,
                          above=g>band, above_open=g>band and l<0,
                          above_open_capped=g>band and cap<0,
                          strong=l>float(band), strong_capped=cap>float(band))
        totals.update(counts)
        print(tag,counts['n'],counts['strict'],counts['capped'],counts['strong_capped'])
        if tag=='ppe_gpqa':
            print('GPQA complete rows, clusters, Athene vs Nemotron gap and half-width in pp',
                  p['n'],p['clusters'],float(100*(u[1][32]-u[12][32])),float(100*band))
    print(dict(totals))
    assert (totals['profiles'],totals['capped'],totals['above_open_capped'],totals['strong_capped'])==(120,461,0,46)
    assert (totals['n'],totals['strict'],totals['above'],totals['above_open'])==(515,251,58,20)


if __name__=='__main__':
    main()
