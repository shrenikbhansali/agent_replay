"""401. Check hand-written negatives on approved tasks, fit a second score on the same real contrast pairs."""
from quality398 import ROOT,OUT,sha,write,read,ready,examples,fit_linear,np
from lessons398 import execute,verified_archive,BOOK
from hand401 import hand,parse
import sys
DEST=OUT/'fixed401'
def stamp():
    return {p.name:sha(p)for p in [BOOK,ROOT/'notes'/'401_hand_pre.md',ROOT/'notes'/'400_controls_pre.md',
        *[ROOT/'src'/(v+'.py')for v in ('hand401','handtrain','treeops','quality398','lessons398')]]}
def frozen():
    x=read(DEST/'weights.json')
    assert x['inputs']==stamp() and x['records']==sha(DEST/'negatives.json')
    return x
def solve():
    v,x,o=verified_archive('7',4);b=ready()['book'];ids=list(b)
    q={k:{}for k in range(7)}
    extra=0
    for u in ids:
        query=b[u]['approved'][0];q[0][u]=query
        z=hand(parse(query))[:6]
        old={x[p]['sql']for p in v['work'][u]['actions']}
        extra+=len(set(z)-old)
        for k in range(6):q[k+1][u]=z[k]if k<len(z)else None
    result,cost=execute(dict(v,dev=ids),q)
    alt={}
    for u in ids:
        base=result[u][0][1]
        assert base
        neg=[]
        for k in range(1,7):
            meta,t=result[u][k]
            if t and t[1]!=base[1]:neg.append([q[k][u],list(meta)])
        alt[u]=dict(approved=b[u]['approved'],hand=neg)
    data=[examples(v,w,k)for k,w in [('actual',b),('hand',alt)]]
    model=fit_linear(*[np.concatenate(z)for z in zip(*data)])
    print('checked',cost,extra,len(data[1][1]),round(sum(data[1][1])),model['rank'],flush=True)
    return alt,dict(inputs=stamp(),cost=cost,extra=extra,fit=model)
def run():
    DEST.mkdir(exist_ok=True)
    alt,z=solve()
    assert not (DEST/'weights.json').exists()
    z['records']=write(DEST/'negatives.json',alt)
    print('frozen',write(DEST/'weights.json',z),flush=True)
def check():
    alt,z=solve();x=frozen()
    assert alt==read(DEST/'negatives.json')
    assert np.allclose(x['fit']['w'],z['fit']['w'],atol=1.e-5)
    assert z['cost']==x['cost']and z['extra']==x['extra']
    print('verified',write(DEST/'checked.json',dict(weights=sha(DEST/'weights.json'))))
if __name__=='__main__':dict(run=run,check=check)[sys.argv[1]]()
