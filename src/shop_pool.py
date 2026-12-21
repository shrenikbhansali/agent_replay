"""309. Assign training episodes without access to evaluation queries. Private cross-fitting labels for graders."""
from shop_world import OUT,ROOT,HOME,read,write,sha,h
from shop_queries import FOLDER
from pathlib import Path
import sys
def partition(query):return 'AB'[int(h('shop309|'+query)[:2],16)%2]
def lists():return OUT/'pools309.json'
def training():
    p=FOLDER/'train_goals.json'
    assert read(FOLDER/'index.json')['split']['train']['private']==sha(p)
    y=read(p)
    groups={k:[]for k in 'AB'}
    for u,v in y.items():groups[partition(v['query'])].append(u)
    m=min(3000,*map(len,groups.values()))//4*4
    ids={k:v[:m]for k,v in groups.items()}
    assert set(groups['A']).isdisjoint(groups['B'])and sum(map(len,groups.values()))==len(y)
    a,b=({y[u]['query']for u in ids[k]}for k in 'AB')
    assert a.isdisjoint(b)
    print('streams',list(map(len,groups.values())),m,[len(a),len(b)],flush=True)
    return ids,y
def make():
    ids,y0=training();m=len(ids['A'])
    assert not lists().exists()
    sig=write(lists(),dict(ids=ids,source=sha(Path(__file__)),note=sha(ROOT/'notes'/'309_family_pre.md'),n=m))
    print('public partition',sig,flush=True)
    p=FOLDER/'dev_goals.json'
    assert read(FOLDER/'index.json')['split']['dev']['private']==sha(p)
    y=read(p)
    match={u:partition(v['query'])for u,v in y.items()}
    held={}
    for c in [400,800,1200,1600,2000,2400,m]:
        if c>m:continue
        a,b=({y0[u]['query']for u in ids[k][:c]}for k in 'AB')
        assert a.isdisjoint(b)
        seen={u:int(v['query']in a|b)for u,v in y.items()}
        print('availability',c,len(a),len(b),sum(t=='A'for t in match.values()),sum(seen.values()),flush=True)
        held[str(c)]=seen
    write(HOME/'families309.json',dict(pool=match,seen=held,streams=sig))
if __name__=='__main__':make()
