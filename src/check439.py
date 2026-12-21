"""Validate the completed arrays of prompts, samples and the corresponding earlier calls."""
from call439 import (ROOT,TASKS,PLAN,SEEDS,HERE,draws,files,name,args,prior,cached,items,sha,GREEDY,SLOTS)
from panelverify import audit,store,tokenizer,verify_model,records,auditfiles,read
from prompts414 import extend
import check414 as prev
import sys,itertools
def stem(s,k):return 'checked439_'+s+'_'+str(k)
def manifest(s,k):return HERE/(stem(s,k)+'.json')
def pins(s,k):return files(s)+auditfiles()+[TASKS,PLAN,ROOT/'src'/'check439.py',prev.manifest(s,k)]
def verified(s,k):
    z=audit(HERE,stem(s,k));assert z['size']==s and z['seed']==k
    assert z['files']=={v.name:sha(v)for v in pins(s,k)}
    return z['records']
def run(s,k):
    tok=tokenizer(s);q=cached();assert q==extend()
    earlier=prev.verified(s,k)['records']
    body={};cost={}
    for v in 'DM':
        [p]=(ROOT/'runs').glob(name(s,v,k)+'_*/complete.json');d=p.parent;z=read(p)
        assert not z['cudnn']and read(d/'args.json')==vars(args(s,v,k))and d.name.endswith('_'+z['job'])
        h=read(d/'hashes.json')
        assert h=={x.name:sha(x)for x in files(s)}and all(sha(d/'code'/p)==t for p,t in h.items())
        verify_model(tok,s,d,k)
        orig,r=prior(s,v,k)
        assert z['requests']==sha(TASKS)and z['model']==sha(orig/'complete.json')
        assert z['plan']==sha(PLAN)and z['adapter']==r['adapter']
        c=cost[v]=dict(job=d.name,key=sha(p),seconds=z['elapsed'],peak=z['memory'],generation={})
        for g in 'MCEJKXRSUV':
            nm=v+'.'+g
            body[nm]=earlier[nm]
        assert set(z['routes'])==set(draws(k))
        for g,(b,seed)in draws(k).items():
            i=z['routes'][g];f=d/(g+'.jsonl')
            assert i['seed']==seed and i['base']==b and i['output']==sha(f)
            t=records(tok,f,items(q,b),i['cost'])
            ref=body[v+'.'+b]
            assert set(t)==set(ref)and len(t)==2680 and all(t[u]['inp']==ref[u]['inp']for u in t)
            body[v+'.'+g]=t
            c['generation'][g]=i['cost']
            print('checked',s,v,k,g,sum(t[u]['sql']!=ref[u]['sql']for u in t),flush=True)
    assert set(body)=={v+'.'+p for v in 'DM'for g in SLOTS.values()for p in g}and len(body)==36
    store(HERE,stem(s,k),pins(s,k),body,cost,dict(size=s,seed=k))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
