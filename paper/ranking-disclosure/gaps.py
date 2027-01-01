"""Tabulate omission bounds and simultaneous paired bands from existing summaries."""
from pathlib import Path
from statistics import median
import json

ROOT=Path(__file__).resolve().parents[2]/'rank2/evidence'


def census(verbose=False):
    total=[0,0,0,0]
    radii=[]
    rows=[]
    common=[]
    for path in sorted((ROOT/'shape').glob('*_shape.json')):
        tag=path.stem.removesuffix('_shape')
        source=json.loads((ROOT/'census'/(tag+'_census.json')).read_text())
        t=source['t']
        b=source['bands']['fband'][0]
        acc=source['utility']
        records=json.loads(path.read_text())['records']
        judges=records['powers']['rows']
        assert [j['model'] for j in judges]==source['models']
        bounds=[j['shapes']['box'] for j in judges]
        assert all(j['covers'] for j in bounds)
        cells=[0]*4
        for k in range(2,t+1):
            if (k & (k-1))==0:
                continue
            order=sorted(range(len(acc)),key=lambda j:-acc[j][k-1])
            a,c=order[:2]
            lead=acc[a][k-1]-acc[c][k-1]
            lower=bounds[a]['lo'][k-2]-max(bounds[j]['hi'][k-2] for j in order[1:])
            radius=sum((bounds[j]['hi'][k-2]-bounds[j]['lo'][k-2])/2 for j in [a,c])
            radii.append((radius,b))
            assert lower<=lead+1e-12
            assert abs(lower)>1e-10 and abs(lead-b)>1e-10
            cell=2*int(lower>0)+int(lead>b)
            cells[cell]+=1
            total[cell]+=1
            if cell==1:
                assert tag in ('h6','h7') and 20 <= k <= 29
            if t==32 and k not in (2,5,10,20,30):
                alternative=[j['shapes']['box'] for j in records['exchange']['rows']]
                assert [j['model'] for j in records['exchange']['rows']]==source['models']
                assert all(j['covers'] for j in alternative)
                other=alternative[a]['lo'][k-2]-max(alternative[j]['hi'][k-2] for j in order[1:])
                assert other<=lead+1e-12
                assert min(abs(other),abs(lower-b),abs(other-b))>1e-10
                common.append((tag,k,lead,b,lower,other))
        if verbose:print(tag,sum(cells),cells)
        rows.append((tag, *cells))
    if verbose:
        print(len(rows),sum(total),total,sum(x>y for x,y in radii),[100*median(col) for col in zip(*radii)])
    assert len(rows)==16 and total==[244,20,213,38] and len(radii)==515
    assert sum(x>y for x,y in radii)==73
    assert len(common)==11*22
    def count(key):
        selected=[r for r in common if r[0] in key]
        def counts(r):
            _,k,g,b,l,h=r
            return [1,g>b,l>0,h>0,l>b,h>b,l<0 and g>b,l<0 and g>b and h>0,
                    l<0 and g>b and h>b,l>b and h<=b]
        return list(map(sum,zip(*map(counts,selected))))
    groups={'all':{r[0] for r in common}, 'both':{'h6','h7'},'M1':{'h7'},'M7':{'h6'},
            'L-G':{'llama_gsm'},'L-M':{'llama_math'}}
    counts={key:count(g) for key,g in groups.items()}
    if verbose:
        print('Table units, measured gap above band, strict wins x2, guaranteed leads above band x2,')
        print('powers unresolved with measured gap above band, how many design resolves or clears, losses')
        for key,values in counts.items():print(key,values)
    return total,rows,radii,counts


if __name__=='__main__':
    census(True)
