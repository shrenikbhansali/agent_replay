"""413. Check both training and inference, combine by output ID and verify the parent chain."""
from scale413 import ROOT,HERE,SIZE,settings,name,draws,frozen,files,sha,DATA,TASKS,records,tasks,WAYS
from panelverify import tokenizer,records as decode_records,verify_model,check,auditfiles,store,audit
import sys
def stem(k):return f'verified413_{SIZE}_{k}'
def manifest(k):return HERE/(stem(k)+'.json')
def deps():return files()+auditfiles()+[TASKS,DATA,ROOT/'src'/'check413.py']
def verified(k):
    z=audit(HERE,stem(k))
    assert z['files']=={p.name:sha(p)for p in deps()}and z['size']==SIZE and z['seed']==k
    return z
def run(k):
    k=int(k);tok=tokenizer(SIZE)
    body={};cost={}
    for v in 'DM':
        a=settings('train',v,k)
        q,z=frozen(a)
        greedy,c1,z1=check(tok,SIZE,name(a),a,files(),records(v),{g:tasks(g)for g in WAYS})
        assert z1==z
        for g in WAYS:body[v+'.'+g]=greedy[g]
        cost[v]=c1
        d,r=frozen(settings('sample',v,k))
        verify_model(tok,SIZE,d,k)
        assert r['model']==sha(q/'complete.json')==c1['key']and r['adapter']==z['adapter']
        assert set(draws(k))==set(r['routes'])
        c=cost[v+'_sample']=dict(job=d.name,key=sha(d/'complete.json'),seconds=r['elapsed'],peak=r['memory'],generation={})
        for g,(key,seed)in draws(k).items():
            a=r['routes'][g];f=d/(g+'.jsonl')
            assert a['seed']==seed and a['base']==key and a['output']==sha(f)
            t=decode_records(tok,f,tasks(key),a['cost']);src=body[v+'.'+key]
            assert set(t)==set(src)and len(t)==2680 and all(t[u]['inp']==src[u]['inp']for u in t)
            body[v+'.'+g]=t;c['generation'][g]=a['cost']
            print('checked draws',SIZE,v,g,sum(src[u]['sql']!=t[u]['sql']for u in src),a['cost']['input'],a['cost']['output'])
    store(HERE,stem(k),deps(),body,cost,dict(size=SIZE,seed=k))
if __name__=='__main__':run(*sys.argv[1:])
