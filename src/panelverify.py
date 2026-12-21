"""Reusable checks on warm starts, supervised suffixes and decode manifests for 372-373."""
from exercisecheck import records,verify_model
from refresh import ROOT,BANK,SEED,get,read,write,sha
from schoollm import batches,tokenize,adjust
from refreshlm import complete
import math,json,sys,os
def tokenizer(s):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+s)),trust_remote_code=False,local_files_only=True)
def check(tok,s,tag,a,files,rows,requests,second=False,live=False):
    import torch
    from safetensors import safe_open
    [p]=(ROOT/'runs').glob(tag+'_*/complete.json');d=p.parent;r=read(p)
    assert not r['cudnn']and read(d/'args.json')==vars(a)and d.name.endswith('_'+r['job'])
    h=read(d/'hashes.json')
    assert h=={q.name:sha(q)for q in files}
    assert all(sha(d/'code'/k)==v for k,v in h.items())
    verify_model(tok,s,d,a.seed)
    assert all(r[k]==v for k,v in read(d/('state.json'if second else'trained.json')).items())
    cost=dict(job=d.name,key=sha(p),seconds=r['elapsed'],peak=r['peak'if second else'memory'],
        trained=r['trained'],input=0,output=0)
    if a.steps:
        assert not live and r['adapter']==sha(d/'adapter.safetensors')and r['trace']==sha(d/'train.json')
        assert max(r['begin'],r['end'])<.025 and a.steps==144 and a.batch==16 and a.peak==1.e-4
        direct=tokenize(tok,get(BANK)['examples']);x=tokenize(tok,rows)
        assert len(x)==len(direct)==2271 and [(u,y)for u,q,y in x]==[(u,y)for u,q,y in direct]
        steps=batches(a.seed,len(x),steps=a.steps,batch=a.batch);hist=read(d/'train.json')
        assert len(hist['stats'])==len(steps)and steps==hist['steps']
        assert sorted([j for v in steps for j in v][:len(x)])==list(range(len(x)))
        if second:
            base,res=complete(s,'adapt','fit')
            assert a.seed==SEED and steps==read(base/'train.json')['steps']
        for i,(js,t)in enumerate(zip(steps,hist['stats'])):
            assert t['lr']==adjust(i,len(steps),a.peak)and math.isfinite(t['grad'])and 0<t['loss']<100
            assert t['input']==sum(len(x[j][1])for j in js)and t['output']==sum(len(x[j][2])for j in js)
            for k in ('input','output'):cost[k]+=t[k]
        with safe_open(d/'adapter.safetensors',framework='pt',device='cpu')as snap:
            n=0
            for k in snap.keys():
                x=snap.get_tensor(k)
                assert 'lora_'in k and x.dtype==torch.float32 and torch.isfinite(x).all()
                n+=x.numel()
            assert n==read(d/'environment.json')['tunable']
        cost['order']=sha(d/'train.json')
    elif live:
        base,res=complete(s,'adapt','fit')
        assert r['model']==sha(base/'complete.json')and r['adapter']==res['adapter']
    else:assert 'adapter'not in r
    outputs=r['outputs'if second else'routes']
    assert set(requests)==set(outputs)
    cost['generation']={}
    body={}
    for g,req in requests.items():
        sub=outputs[g];path=d/(g+'.jsonl')
        assert sha(path)==sub['output']
        body[g]=records(tok,path,req,sub['cost'])
        assert len(body[g])==2680
        cost['generation'][g]=sub['cost']
    print('checked',s,tag,a.steps,cost['input'],cost['output'],round(r['elapsed'],1),flush=True)
    return body,cost,r
def auditfiles():
    return [ROOT/'src'/(n+'.py')for n in ('panelverify','exercisecheck','draftcheck','schoollm','sql_write')]
def audit(d,tag):
    p=d/(tag+'.json');z=read(p)
    assert all(sha(ROOT/'src'/k)==v for k,v in z['files'].items()if k.endswith('.py'))
    return z
def store(d,tag,files,body,cost,extra):
    d.mkdir(exist_ok=True)
    p=d/(tag+'.json');assert not p.exists()
    print('frozen',p.name,write(p,dict(files={q.name:sha(q)for q in files},records=body,runs=cost,**extra)))

