"""Secondary arithmetic on the same existing endpoints, counted by judge pair."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json

E=Path(__file__).resolve().parents[3]/'rank2/evidence'
groups=Counter()
for file in sorted((E/'shape').glob('*_shape.json')):
    tag=file.stem.removesuffix('_shape')
    data=json.loads((E/'census'/(tag+'_census.json')).read_bytes())
    t=data['t']
    u=data['utility']
    b=data['bands']['fband'][0]
    records=json.loads(file.read_bytes())['records']
    powers={2**i for i in range(1,t.bit_length())}
    common=set(range(2,33))-powers-{2,5,10,20,30} if t==32 else set()
    assert [row['model'] for row in records['powers']['rows']] == data['models']
    if common:
        assert [row['model'] for row in records['exchange']['rows']] == data['models']
    panel=Counter()
    for k in range(2,t+1):
        if k in powers:
            continue
        top=set(sorted(range(data['j']),key=lambda i:-u[i][k-1])[:2])
        for j,h in combinations(range(data['j']),2):
            if u[j][k-1]<u[h][k-1]:
                j,h=h,j
            d=u[j][k-1]-u[h][k-1]
            def lead(grid):
                rows=records[grid]['rows']
                lo=rows[j]['shapes']['box']['lo'][k-2]
                hi=rows[h]['shapes']['box']['hi'][k-2]
                assert lo-hi<=d+1.e-11
                return lo-hi
            l=lead('powers')
            panel['pairs']+=1
            if d>b:
                if {j,h}==top:
                    panel['top_two']+=1
                    panel['top_two_open']+=int(l<0)
                    if k in common:
                        panel['top_two_common']+=1
                        panel['top_two_common_open']+=int(l<0)
                panel['above']+=1
                assert min(d-b,abs(l))>1e-10
                panel['open']+=int(l<0)
                if k in common:
                    g=lead('exchange')
                    assert abs(g)>1e-10
                    panel['common_above']+=1
                    panel['common_open']+=int(l<0)
                    panel['alternative_open']+=int(g<0)
                    panel['newly_open']+=int(g<0<l)
    groups.update(panel)
    print(tag,dict(panel))
print('total',dict(groups))
assert groups == Counter(pairs=12658, above=3820, open=63, common_above=2729,
                         common_open=49, alternative_open=0, newly_open=0,
                         top_two=58, top_two_open=20, top_two_common=51, top_two_common_open=18)
