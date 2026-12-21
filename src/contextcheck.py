"""366. Independently verify the training context, ordered pairs, saved adapter and records."""
from contextlm import ROOT,DATA,TASKS,read,write,sha,scripts,name,args,SEED,tokenize,tasks,batches
from contextbank import D,create,records,VARS,TYPES
from refreshcheck import trusted
from schoollm import adjust
from draftcheck import parse
from pathlib import Path
import math,sys,json,collections,numpy as np
def manifest(s,v):return D/f'views366_{s}_{v}.json'
def files(s):return scripts(s)+[DATA,TASKS]+[ROOT/'src'/n for n in ('contextcheck.py','draftcheck.py','refreshcheck.py')]
def checked(s,v):
    r=read(manifest(s,v));assert r['source']=={p.name:sha(p)for p in files(s)}
    return r
def check(s,v):
    import torch
    from transformers import AutoTokenizer
    from safetensors import safe_open
    from sql_write import pack,batches as chunks
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+s)),local_files_only=True,trust_remote_code=False)
    [p]=(ROOT/'runs').glob(name(s,v)+'_*/complete.json')
    d=p.parent;r=read(p)
    a=args(s,v)
    assert vars(a)==read(d/'args.json')and d.name.endswith('_'+r['job'])
    assert r['corpus']==sha(DATA)and r['requests']==sha(TASKS)and r['trace']==sha(d/'train.json')
    assert r['adapter']==sha(d/'adapter.safetensors')and not r['cudnn'] and max(r['begin'],r['end'])<.025
    env=read(d/'environment.json')
    assert env['seed']==SEED and env['rank']==8 and env['target']=='full'and env['model']==read(ROOT/'env'/f'olmo{s}.json')
    fileset=read(d/'hashes.json')
    assert fileset=={p.name:sha(p)for p in scripts(s)}
    assert all(sha(d/'code'/k)==h for k,h in fileset.items())
    valid=read(d/'trained.json')
    for k,z in valid.items():assert r[k]==z
    data=create()
    assert data==read(DATA)
    sample=tokenize(tok,records(v,data));direct=tokenize(tok,records('D',data))
    assert [(u,a)for u,q,a in sample]==[(u,a)for u,q,a in direct]and len(direct)==2271
    base=trusted(s,'adapt')
    steps=batches(SEED,len(sample),steps=a.steps,batch=a.batch)
    hist=read(d/'train.json')
    assert steps==hist['steps']==read(ROOT/'runs'/base['fit']['job']/'train.json')['steps']
    assert len(hist['stats'])==len(steps)==144
    for i,(ids,z)in enumerate(zip(steps,hist['stats'])):
        assert z['lr']==adjust(i,len(steps),a.peak)and 0<z['loss']<100 and math.isfinite(z['grad'])
        assert z['input']==sum(len(sample[j][1])for j in ids)
        assert z['output']==sum(len(sample[j][2])for j in ids)
    costs=dict(job=d.name,key=sha(p),wall=r['elapsed'],peak=r['memory'],train=r['trained'],
         **{k:sum(z[k]for z in hist['stats'])for k in ('input','output')})
    assert costs['output']==base['fit']['output']
    with safe_open(d/'adapter.safetensors',framework='pt',device='cpu')as z:
        n=0
        for key in z.keys():
            x=z.get_tensor(key)
            assert 'lora_'in key and x.dtype==torch.float32 and torch.isfinite(x).all()
            n+=x.numel()
        assert n==env['tunable']
    gen={}
    for g in TYPES:
        part=d/(g+'.jsonl')
        assert sha(part)==r['routes'][g]['output']
        cost=r['routes'][g]['cost'];refs=base['records'][g]
        case=[json.loads(line)for line in part.open()]
        z=pack(tasks(g),tok,3936)
        assert len(case)==len(refs)==cost['n']==2680
        assert [q['uid']for q in case]==[u for u,p in z]and {u for u,p in z}==set(refs)
        assert cost['input']==sum(len(p)for u,p in z)==sum(z['inp']for z in refs.values())
        assert cost['output']==sum(len(q['ids'])for q in case)
        assert cost['exhausted']==sum(not q['eos']for q in case)
        i=uncut=0
        for grp in chunks(z,64,32768,160):
            m=len(grp);n=max(len(y['ids'])for y in case[i:i+m])
            uncut+=m*(len(grp[-1][1])+n);i+=m
        assert cost['uncut']==uncut
        items={};forms=collections.Counter()
        for q,(u,p)in zip(case,z):
            assert q['inp']==len(p)==refs[u]['inp']
            ids=q['ids'];end=q['eos']
            assert 1<=len(ids)<=160 and ids.count(tok.eos_token_id)==int(end)
            if end:assert ids[-1]==tok.eos_token_id
            else:assert len(ids)==160
            text=tok.decode(ids[:-1]if end else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            assert text==q['response']
            sql,how=parse(text,end)
            items[u]=dict(sql=sql,how=how,eos=end,inp=len(p),out=len(ids))
            forms[how]+=1
        print('verified',s,v,g,cost,forms,flush=True)
        gen[g]=items
    target=manifest(s,v)
    assert not target.exists()
    print('frozen',s,v,costs,write(target,dict(source={p.name:sha(p)for p in files(s)},cost=costs,records=gen)))
if __name__=='__main__':check(*sys.argv[1:])
