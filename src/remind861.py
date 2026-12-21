"""Recover a renderer from the nearest practice request. No use of a reference or an assessment outcome."""
import sqlite3,os,sys,collections
import recall850 as rank
import replicate746 as stream
from replicate746 import ROOT,Path,hx,load,sha,put,train
DOC=ROOT/'notes/861_pre.md'
OUT=ROOT/'results/program/861'
FITS=train.PAIRED
MODELS=('olmo7','olmo1','olmo13','zd')
def pins():
    p=rank.pins()
    for q in (Path(__file__),Path(rank.__file__),Path(stream.__file__),Path(train.__file__),DOC,
        rank.OUT/'checked.json',rank.OUT/'rows.json',*(stream.loc(m)for m in MODELS)):
        p['files'][str(q.resolve().relative_to(ROOT))]=sha(q)
    return p
def nextmap(v):
    return v[0]+str(int(v[-1])%3+1)
def route():
    r,_=rank.read();docs,q=rank.queries()
    assert set(r)==set(q)
    recipes={v:train.assignments(v)for v in FITS}
    for m in MODELS:
        past=load(stream.loc(m))
        assert past['assign']==recipes
    # Resolve the archive instructions before receiving a query. A missing association gets the default renderer.
    policy={v:{u:recipes[v].get(hx(z['action']),{}).get('sign',1)for u,z in docs.items()}for v in FITS}
    for v,d in policy.items():
        assert len(d)==100 and collections.Counter(d.values())=={-1:36,1:64}
        w=nextmap(v)
        assert w!=v and nextmap(nextmap(w))==v
    rows={}
    for k,near in r.items():
        rows[k]={}
        for h in 'EW':
            u=near[h][0]
            rule={v:policy[v][u]for v in FITS}
            assert set(rule.values())<={-1,1}
            rows[k][h]=dict(source=u,choice=rule)
    counts={h:{v:sum(z[h]['choice'][v]==1 for z in rows.values())for v in FITS}for h in 'EW'}
    assert sum(x['E']['source']==x['W']['source']for x in rows.values())==570
    return rows,counts
def access():
    check=OUT/'checked.json';q=load(check)
    assert q['pins']==pins()and q['choices']==sha(OUT/'choices.json')
    x,c=route()
    assert c==q['counts']and x==load(OUT/'choices.json')
    return x,sha(check)
def main():
    sig=pins();rows,counts=route()
    assert sig==pins()
    OUT.mkdir(exist_ok=False)
    print('sealed',put(OUT/'checked.json',dict(pins=sig,job=os.environ['SLURM_JOB_ID'],
                counts=counts,choices=put(OUT/'choices.json',rows))),counts,flush=True)
    assert access()[0]==rows
if __name__=='__main__':os.umask(0o077);main()
