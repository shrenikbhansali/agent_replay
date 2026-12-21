"""Count retrieved examples from the already verified deployment IDs, across rounds."""
import csv,collections,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'skills'/'spider'/'learn348'/'teaching381'/'loop384'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def run():
    z=[]
    for s in ('7','1'):
        folder=OUT/f'pooled418_389_{s}_3841_3842_3843'
        proof=read(folder/'summary.json')
        tables={}
        for name in ('stages','service'):
            path=folder/(name+'.csv')
            assert digest(path)==proof['output'][path.name]
            with path.open()as f:tables[name]={(r['arm'],r['seed'],int(r['step'])):r for r in csv.DictReader(f)}
        for arm in ('separate','nested','blend'):
            for seed in ('3841','3842','3843'):
                k=f'rare389_{s}_{arm}_{seed}'
                assert proof['inputs'][f'{arm}_{seed}']==digest(OUT.parent/'rare389'/k/'scores.json')
                [p]=(ROOT/'runs').glob(k+'_*/complete.json')
                body=read(p)
                for t in (1,2,3):
                    d=p.parent/str(t)
                    e=body['stages'][t-1]
                    assert digest(d/'stage.json')==e
                    stage=read(d/'stage.json')
                    assert digest(d/'retrieved.json')==stage['lookup']
                    m=read(d/'retrieved.json')
                    assert len(m)==(2681 if t<3 else 1244)
                    assert set(map(len,m.values()))<={0,3}
                    n=sum(bool(x)for x in m.values())
                    distinct=len(set(q for row in m.values()for q in row))
                    served=tables['service'][arm,seed,t]
                    results=tables['stages'][arm,seed,t]
                    z.append(dict(size=s,arm=arm,seed=seed,step=t,requests=len(m),retrieved=n,missing=len(m)-n,
                        distinct=distinct,served=served['served'],chosen=results['chosen'],alternatives=served['disagree'],
                        tokens=results['input'],memory_win=results['memory_only'],stored=served['Mstore']))
    f=OUT/'reads389.csv'
    with f.open('w')as h:
        w=csv.DictWriter(h,fieldnames=z[0]);w.writeheader();w.writerows(z)
    for s,arm in dict.fromkeys((u['size'],u['arm'])for u in z):
        I=[u for u in z if u['size']==s and u['arm']==arm]
        def total(key):return sum(float(u[key])for u in I)/3
        print(s,arm,'miss by step',*[sum(u['missing']for u in I if u['step']==k)for k in (1,2,3)],
            'totals',*[round(total(k),2)for k in ('served','alternatives','retrieved')],
            'final distinct',*[u['distinct']for u in I if u['step']==3],
            'tokens',round(sum(float(u['tokens'])for u in I if u['step']==3)/3),
            'avg acc',round(100*total('chosen')/3,2))
    print(len(z),digest(f))
if __name__=='__main__':run()

