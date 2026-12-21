"""354. A clean interface from an agent to a different LM. Sealed corpora of approved input-output pairs."""
from drafts import ROOT,HOME,sha,read,write,public,hashed
import sys,math,random,json,collections
from pathlib import Path
DEST=HOME/'teach354'
def sources():return [ROOT/'notes'/'354_generation_pre.md',ROOT/'src'/'school.py']
def stem(m,w,k):return f'{m}_{w}_{k}'
def loc(m,w,k):return DEST/(stem(m,w,k)+'.json')
def batches(seed,n,steps=192,batch=16):
    r=random.Random(int(seed));a=[]
    assert n>0
    while len(a)<batch*steps:
        epoch=list(range(n));r.shuffle(epoch);a.extend(epoch)
    return [a[i:i+batch]for i in range(0,steps*batch,batch)]
def corpus(m,w,k):
    source=loc(m,w,k)
    pack=read(source)
    assert pack['files']=={p.name:sha(p)for p in sources()}
    assert len(set(z[0]for z in pack['examples']))==len(pack['examples'])
    return pack['examples']
def prompts():
    p=DEST/'requests.json'
    a=read(p)
    assert a['root']==sha(HOME/'prompts.json')
    return a['prompts']
def extract(m,w):
    from querystats import rows
    from querybasis import raw,pieces
    from queryreplay import locate
    x=rows(m,w,('main',))
    folder,k=locate(m,w,'main')
    v,q,o=raw(m,w)
    basis=read(HOME/'prompts.json')
    prefix={u:basis[t['actions'][1]]for u,t in v['work'].items()}
    query=DEST/'requests.json'
    item=dict(root=sha(HOME/'prompts.json'),prompts=[[u,prefix[u]]for u in v['dev']])
    if query.exists():assert read(query)==item
    else:write(query,item)
    ids=v['stream']
    cases=collections.defaultdict(list)
    def add(arm,idx):
        pos=x[arm]['stream'][idx];assert pos>=0 and x[arm]['bits'][idx]
        u=ids[idx]
        s=q[v['work'][u]['actions'][pos]]['sql']
        assert s is not None and o[u]['meta'][pos][0]=='ok'
        return [u,prefix[u],s]
    for arm in ('B','P'):
        cases[arm+'all']=[add(arm,i)for i,z in enumerate(x[arm]['bits'])if z]
    lo=0
    balance=[]
    for stage,hi in enumerate(pieces(len(ids))):
        group=collections.defaultdict(list)
        for i in range(lo,hi):group[x['B']['bits'][i],x['P']['bits'][i]].append(i)
        common=group[1,1];lb=group[1,0];lp=group[0,1]
        key=lambda i:hashed(f'354|{m}|{w}|'+ids[i])
        nb=min(len(lb),len(lp))
        plan=list(zip(common,common))+list(zip(sorted(lb,key=key)[:nb],sorted(lp,key=key)[:nb]))
        plan.sort(key=lambda z:hashed('354pair|'+ids[z[0]]+'|'+ids[z[1]]))
        balance.append([len(common),len(lb),len(lp),nb])
        for i,j in plan:
            cases['Bequal'].append(add('B',i))
            cases['Pequal'].append(add('P',j))
        lo=hi
    assert lo==len(ids)
    origin=dict(collector=folder.name,job=sha(folder/'complete.json'),balance=balance,
        files={p.name:sha(p)for p in sources()})
    for name,records in cases.items():
        assert len(records)==len(set(r[0]for r in records))
        path=loc(m,w,name)
        a=dict(files=origin['files'],examples=records)
        if path.exists():assert a==read(path)
        else:write(path,a)
        origin[name]=sha(path)
        print('approved',m,w,name,len(records),max(map(lambda r:len(r[2]),records)),sha(path)[:10])
    write(loc(m,w,'audit'),origin)
    print('balanced',balance)
if __name__=='__main__':extract(sys.argv[1],int(sys.argv[2]))
