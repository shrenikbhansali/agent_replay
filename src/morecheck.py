"""390. Verify the extra draws have matching prompts and the approved seed 3732/3733 parents."""
from panelverify import tokenizer,records,verify_model,auditfiles,store,audit
from moresamples import ROOT,HERE,draws,name,args,tasks,files,read,write,sha,TASKS,prior
from repcheck import verified as old,manifest as parent
import sys
def stem(s,k):return f'verified390_{s}_{k}'
def manifest(s,k):return HERE/(stem(s,k)+'.json')
def deps(s,k):return files(s)+auditfiles()+[TASKS,parent(s,k),ROOT/'src'/'morecheck.py']
def verified(s,k):
    z=audit(HERE,stem(s,k))
    assert z['files']=={p.name:sha(p)for p in deps(s,k)}
    return z
def run(s,k):
    k=int(k)
    tok=tokenizer(s)
    prev=old(s,k)
    base=prev['records']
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
        assert r['adapter']==z['adapter']
        assert set(draws(k))==set(r['routes'])
        c=cost[v]=dict(job=d.name,key=sha(p),seconds=r['elapsed'],peak=r['memory'],generation={})
        for g in 'DMXG':body[v+'.'+g]=base[v+'.'+g]
        for g,(key,seed)in draws(k).items():
            a=r['routes'][g];f=d/(g+'.jsonl')
            assert a['seed']==seed and a['base']==key and a['output']==sha(f)
            t=records(tok,f,tasks(key),a['cost'])
            src=body[v+'.'+key]
            assert set(t)==set(src)and len(t)==2680 and all(t[u]['inp']==src[u]['inp']for u in t)
            body[v+'.'+g]=t
            c['generation'][g]=a['cost']
            print('checked',s,v,g,sum(src[u]['sql']!=t[u]['sql']for u in src),a['cost']['input'],a['cost']['output'])
    store(HERE,stem(s,k),deps(s,k),body,cost,dict(size=s,seed=k))
if __name__=='__main__':run(*sys.argv[1:])
