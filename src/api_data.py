"""Tool protocol. No dependency on pyarrow or the raw dataset after partitioning."""
import json,re,math
from collections import Counter,defaultdict
from solver_data import ROOT,sha,read,write,hashid
OUT=ROOT/'results'/'skills'/'api'
def fn(split,what):return OUT/f'{split}265_{what}.json'
def order(tag,key):return hashid('265|'+str(tag)+'|'+str(key))
def dump(t):return json.dumps(t,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)
def names(row):return tuple(x['name']for x in row['answer'])
def split():
    elig=OUT/'eligible265.json';docs=OUT/'pages265.json'
    allx=read(elig)
    counts=Counter(k for row in allx if len(names(row))==2 for k in names(row))
    used=sorted((k for k,v in counts.items()if v>=20),key=lambda x:order('tools',x))
    assert len(used)==69
    held=set(used[:14])
    pages=read(docs)
    manifest=dict(files={p.name:sha(p)for p in (elig,docs)},held=sorted(held))
    def put(f,x):manifest['files'][f.name]=write(f,x)
    put(fn('all','pages'),{k:pages[k]for k in sorted(used)})
    put(fn('train','pages'),{k:pages[k]for k in sorted(used)if k not in held})
    one=defaultdict(list);two={};seen=set()
    for x in allx:
        ns=names(x)
        if not set(ns)<=set(used):continue
        norm=' '.join(x['q'].lower().split())
        if norm in seen:continue
        seen.add(norm)
        if len(ns)==1:one[ns[0]].append(x)
        else:two[x['uid']]=x
    train={};new={}
    for k,xs in sorted(one.items()):
        xs=sorted(xs,key=lambda x:order('one',x['uid']))
        m=0 if k in held else len(xs)*4//5
        for i,x in enumerate(xs):
            (train if i<m else new)[x['uid']]=x
    assert len({names(x)for x in train.values()})==55
    for split,xs in [('train',train),('single',new)]:
        ids=sorted(xs,key=lambda u:order('stream',u))
        put(fn(split,'tasks'),{u:dict(q=xs[u]['q'],name=names(xs[u])[0])for u in ids})
        put(fn(split,'y'),{u:xs[u]['answer'][0]['arguments']for u in ids})
        print(split,len(ids))
    trcalls=set(dump(x['answer'][0])for x in train.values())
    groups=set()
    for split in ('dev','confirm'):
        us=sorted([u for u,x in two.items() if (int(order('pair','|'.join(names(x))),16)%3==0)==(split=='dev')],
             key=lambda u:order('stream',u))
        gs={names(two[u])for u in us}
        assert groups.isdisjoint(gs);groups.update(gs)
        tasks={};y={};nheld=Counter();rep=Counter()
        pool=list(sorted(new))
        for u in us:
            x=two[u]
            ns=set(names(x))
            j=int(order('lookup',u),16)%len(pool)
            while names(new[pool[j]])[0]in ns:j=(j+1)%len(pool)
            hit=pool[j];a=names(new[hit])[0]
            catalog=sorted(set(used)-ns-{a},key=lambda k:order('fill|'+u,k))[:5]+[a]+sorted(ns)
            assert len(set(catalog))==8
            tasks[u]=dict(q=x['q'],first=new[hit]['q'],uid0=hit,tools=sorted(catalog,key=lambda k:order('order|'+u,k)))
            y[u]=dict(first=a,answer=x['answer'])
            nheld[len(ns&held)]+=1
            rep[sum(dump(v)in trcalls for v in x['answer'])]+=1
        put(fn(split,'tasks'),tasks)
        put(fn(split,'y'),y)
        manifest[split]=dict(rows=len(us),pairs=len(gs),nheld=nheld,repeated=rep)
        print(split,len(us),len(gs),nheld,rep)
    write(fn('all','manifest'),manifest)
def asobj(kvs):
    out=dict(kvs)
    if len(out)!=len(kvs):raise ValueError('duplicate')
    return out
def invalid(v):raise ValueError(v)
def parse(text):
    s=text.strip()
    fence=re.fullmatch(r'\x60{3}(?:json)?\s*(.*?)\s*\x60{3}',s,re.DOTALL|re.I)
    if fence:s=fence[1]
    obj=json.loads(s,object_pairs_hook=asobj,parse_constant=invalid)
    if not isinstance(obj,dict):raise ValueError('object')
    return obj
def equal(a,b):
    if type(a) in (int,float):
        return type(b)in (int,float)and (type(a)==int or math.isfinite(a))and a==b
    if type(a)!=type(b):return False
    if type(a)==list:return len(a)==len(b)and all(equal(i,j)for i,j in zip(a,b))
    if type(a)==dict:return a.keys()==b.keys()and all(equal(a[k],b[k])for k in a)
    return a==b
def accepted(text,target):
    try:return equal(parse(text),target)
    except (ValueError,RecursionError,OverflowError):return False
def tests():
    t={'a':[True,2]}
    good='{"a":[true,2.0]}'
    assert accepted(good,t)and accepted(('\x60'*3)+'json\n'+good+'\n'+('\x60'*3),t)
    for x in ['{"a":[1,2]}','{"a":[true,2],"a":[true,2]}','{"a":[true,2],"b":0}','{"a":[true,NaN]}','{"a":[true,2.0e999]}','[true,2]','x'+good]:
        assert not accepted(x,t)
    print('checker tests pass')
if __name__=='__main__':tests();split()
