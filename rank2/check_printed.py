"""Offline replay of the published and withheld decisions added to this paper."""
from hashlib import sha256
from fractions import Fraction as Q
from pathlib import Path
import json
from rank2.reader import decisions,verify
ROOT=Path(__file__).resolve().parents[1]

def get(relative):return json.loads((ROOT/relative).read_bytes())

def run():
    if not __debug__:raise RuntimeError('Assertions required')
    z=get('prereg/rank2_opponent_reports.json')
    data=get('rank2/evidence/opponent_assess.json')
    proof=ROOT/'rank2/evidence/translation'
    if not proof.exists():proof=ROOT/'.bench/rank2'/z['job']
    n=0
    for lang,grids in z['directions'].items():
        u=data['directions'][lang]['curve']
        for name,item in grids.items():
            p=proof/f'{lang}_{name}.json'
            assert sha256(p.read_bytes()).hexdigest()==item['proof']
            table=item['table']
            cert=json.loads(p.read_bytes())
            r=decisions(table,cert)
            intervals=verify(table,cert)
            a=data['directions'][lang]['columns'][name]
            assert [v['choice'] for v in r['chosen']]==item['picks']
            assert [float(Q(v['worst'])) for v in r['chosen']]==a['bounds']
            assert r['counts']['1/1000']==a['count']
            for j,row in enumerate(u):
                assert abs(row[0]-float(Q(table['f1'])))<1e-13
                for (lo,hi),v in zip(intervals[j],row[1:],strict=True):
                    assert float(lo)-1e-13<=v<=float(hi)+1e-13
            for k,choice in enumerate(item['picks']):
                best=max(row[k+1] for row in u)
                for method in ['picks','linear','log']:
                    gap=best-u[item[method][k]][k+1]
                    assert abs(gap-a[method]['by_k'][k])<1.e-13
                assert best-u[choice][k+1]<=a['bounds'][k]+1.e-13
            n+=1
    assert n==15
    print('PASS. Verified 15 table proofs and decisions against aggregate translation curves.')
if __name__=='__main__':run()
