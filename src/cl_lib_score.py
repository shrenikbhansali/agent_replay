"""Use only the ordinary generated answer and explicit patch text in the external resolver."""
from cl_lib import VIEWS,parse_question
from collections import defaultdict
import numpy as np

def parse(text):
    return tuple(x.strip()for x in text.split(','))

def valid(x):
    return bool(x) and all(v.isidentifier() for v in x) and len(x)==len(set(x))

def resolve(text,prior):
    api,mode,cards=parse_question(text)
    name=api.split(' @ ')[0]
    keys=[c for c in cards if c[0]==name]
    assert len(keys)<=1
    if mode=='audit'or not keys or not valid(prior):return prior
    _,key,anchor,status=keys[0]
    y=list(prior)
    if status=='OFF':
        if key in y:y.remove(key)
    elif key not in y:
        if anchor=='@start':place=0
        elif anchor in y:place=y.index(anchor)+1
        else:return prior
        y.insert(place,key)
    return tuple(y)

METRICS=('D','listed','edited','other','review','F','R','J','switch','stale','stale_if_base','local','local_valid','edit_local','unaffected','format')
def byitem(rows,words):
    assert len(rows)==len(words)
    g=defaultdict(dict)
    for x,y in zip(rows,words):
        code=(x['key'],x['style'])
        assert x['view']not in g[code]
        g[code][x['view']]=(x,parse(y))
    out=[]
    for (api,style),rec in g.items():
        assert list(rec)==list(VIEWS)
        d,l,h,o,r=VIEWS
        x=rec[d][0]
        name=x['name']
        truth={v:parse(z[0]['y'])for v,z in rec.items()}
        raw={v:z[1] for v,z in rec.items()}
        assert all(valid(z) for z in truth.values())
        assert truth[d]==truth[l]==truth[o]==truth[r]!=truth[h]
        assert (name in truth[l])!=(name in truth[h])
        remove=lambda seq:tuple(k for k in seq if k!=name)
        assert remove(truth[l])==remove(truth[h])
        for arm in ('direct','resolve'):
            p=raw if arm=='direct'else {v:resolve(z[0]['text'],raw[d])for v,z in rec.items()}
            hit={v:y==truth[v]for v,y in p.items()}
            def has(v):return (name in p[v])==(name in truth[v])
            f=hit[l] and hit[h];a=hit[l] and hit[o] and hit[r];j=all(hit.values())
            good=all(valid(z)for z in p.values())
            local=has(l)and has(h)
            if arm=='resolve':assert j==hit[d]
            metrics=(hit[d],hit[l],hit[h],hit[o],hit[r],f,a,j,p[l]!=p[h],p[h]==truth[d],
                hit[d] and p[h]==truth[d],local,local and valid(p[l])and valid(p[h]),has(h),
                all(remove(p[v])==remove(truth[v])for v in (l,h)),good)
            out.append(dict(api=api,style=style,lib=x['lib'],arm=arm,direction=x['direction'],position=x['position'],
                         **dict(zip(METRICS,map(int,metrics),strict=True))))
    return out

def report(rows,words):
    data=byitem(rows,words)
    g=defaultdict(list)
    for row in data:g[row['style']+'_'+row['arm']].append(row)
    return {arm:{m:float(np.mean([x[m]for x in vals]))for m in METRICS}for arm,vals in g.items()}
def short(s):
    return [round(100*s['known_direct'][m],2)for m in ('D','F','R','J','edited','local')]


