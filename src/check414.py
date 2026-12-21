"""Validate 414 on fresh examples, orders and samples against frozen 373/380/390."""
from panelverify import tokenizer,records,verify_model,auditfiles,store,audit
from call414 import ROOT,HERE,draws,name,args,items,files,read,write,sha,TASKS,PLAN,prior,SEEDS
from prompts414 import extend,cached
from repcheck import verified as greedy,manifest as train
import sys,samplecheck,morecheck
def stem(s,k):return f'verified414_{s}_{k}'
def manifest(s,k):return HERE/(stem(s,k)+'.json')
def deps(s,k):
    m=samplecheck.manifest(s)if k==SEEDS[0]else morecheck.manifest(s,k)
    return files(s)+auditfiles()+[TASKS,PLAN,train(s,k),m,ROOT/'src'/'check414.py']
def verified(s,k):
    z=audit(HERE,stem(s,k))
    assert z['files']=={p.name:sha(p)for p in deps(s,k)}and z['size']==s and z['seed']==k
    return z
def run(s,k):
    k=int(k)
    tok=tokenizer(s)
    plan=cached()
    assert plan==extend()
    prev=greedy(s,k)
    old=samplecheck.verified(s)if k==SEEDS[0]else morecheck.verified(s,k)
    body={};cost={}
    for v in 'DM':
        [p]=(ROOT/'runs').glob(name(s,v,k)+'_*/complete.json');d=p.parent;r=read(p)
        assert not r['cudnn']and read(d/'args.json')==vars(args(s,v,k))and d.name.endswith('_'+r['job'])
        h=read(d/'hashes.json')
        assert h=={q.name:sha(q)for q in files(s)}
        assert all(sha(d/'code'/k)==t for k,t in h.items())
        verify_model(tok,s,d,k)
        q,z=prior(s,v,k)
        assert r['model']==sha(q/'complete.json')==prev['runs'][v]['key']and r['requests']==sha(TASKS)
        assert r['adapter']==z['adapter']and r['plan']==sha(PLAN)
        assert set(draws(k))==set(r['routes'])
        c=cost[v]=dict(job=d.name,key=sha(p),seconds=r['elapsed'],peak=r['memory'],generation={})
        for g in 'DMXCE':
            key=v+'.'+g
            body[key]=old['records'][key]
            if g in 'DMX':assert body[key]==prev['records'][key]
        for g,(key,seed)in draws(k).items():
            a=r['routes'][g];f=d/(g+'.jsonl')
            assert a['seed']==seed and a['base']==key and a['output']==sha(f)
            t=records(tok,f,items(plan,key),a['cost'])
            src=body[v+'.'+('M'if g in 'PQJK'else 'X')]
            assert set(t)==set(src)and len(t)==2680
            if g in 'RSPQTW':assert max(abs(t[u]['inp']-src[u]['inp'])for u in t)<=int(g in 'PQTW')
            body[v+'.'+g]=t
            c['generation'][g]=a['cost']
            print('checked',s,v,g,sum(src[u]['sql']!=t[u]['sql']for u in src),a['cost']['input'],a['cost']['output'])
    store(HERE,stem(s,k),deps(s,k),body,cost,dict(size=s,seed=k))
if __name__=='__main__':run(*sys.argv[1:])
