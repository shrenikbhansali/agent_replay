"""354. Check every training example against the decision history and every decoded sequence."""
from school import ROOT,DEST,HOME,loc,stem,corpus,prompts,sources,batches,sha,read,write,hashed
from schoollm import tag,scripts,tokenize,adjust,encode
from draftcheck import parse
from pathlib import Path
import os,sys,json,math,collections
ARMS=('base','Ball','Pall','Bequal','Pequal')
def outputdir(m,w,size,seed):
    return DEST/f'run354_{m}_{w}_{size}_{seed}'
def access(m,w,k,size,seed):
    [p]=(ROOT/'runs').glob(tag(m,w,k,size,seed)+'_*/complete.json')
    d=p.parent;a=read(d/'args.json');r=read(p)
    assert r['job']==d.name.split('_')[-1] and a==dict(m=m,width=w,collection=k,size=size,seed=seed,rank=8,
              steps=0 if k=='base'else 192,batch=16,peak=1.e-4,limit=160)
    h=read(d/'hashes.json')
    assert {q.name:sha(q)for q in scripts(size)}==h and all(sha(d/'code'/q)==v for q,v in h.items())
    assert r['requests']==sha(DEST/'requests.json')and r['output']==sha(d/'outputs.jsonl')
    env=read(d/'environment.json')
    assert env['seed']==seed and env['rank']==8 and env['target']=='full'and env['model']==read(ROOT/'env'/f'olmo{size}.json')
    return d,a,r
def verified_archive(m,w):
    from querystats import rows
    from querybasis import raw,pieces
    from queryreplay import locate
    d,k=locate(m,w,'main');src=read(loc(m,w,'audit'))
    assert src['collector']==d.name and src['job']==sha(d/'complete.json')
    v,x,o=raw(m,w);probes=read(HOME/'prompts.json')
    base=lambda u:probes[v['work'][u]['actions'][1]]
    dev=prompts()
    assert dev==[[u,base(u)]for u in v['dev']]
    logs=rows(m,w,('main',));ids=v['stream'];buckets={};f={}
    for k in 'BP':
        f[k]={}
        for u,s,j in zip(ids,logs[k]['bits'],logs[k]['stream']):
            if s:
                assert j>=0 and o[u]['meta'][j][0]=='ok'
                f[k][u]=[u,base(u),x[v['work'][u]['actions'][j]]['sql']]
        assert src[k+'all']==sha(loc(m,w,k+'all'))and list(f[k].values())==corpus(m,w,k+'all')
        assert src[k+'equal']==sha(loc(m,w,k+'equal'))
        buckets[k]=corpus(m,w,k+'equal')
        assert all(f[k][r[0]]==r for r in buckets[k])
    l,r=buckets['B'],buckets['P'];assert len(l)==len(r)
    shared=set(f['B'])&set(f['P'])
    assert shared=={q[0]for q,z in zip(l,r)if q[0]==z[0]}
    lo=0;stage=[]
    for hi in pieces(len(ids)):
        us=set(ids[lo:hi]);uB=us&set(f['B']);uP=us&set(f['P'])
        b=uB-uP;p=uP-uB
        n=min(len(b),len(p))
        stage.append([len(uB&uP),len(b),len(p),n])
        for arm,s in zip((l,r),(b,p)):
            actual=set(z[0]for z in arm)&us-shared
            expected=set(sorted(s,key=lambda u:hashed(f'354|{m}|{w}|'+u))[:n])
            assert actual==expected
        lo=hi
    assert src['balance']==stage
    return v,x,o
def replay(m,w,size,seed,arms=ARMS):
    import torch
    from transformers import AutoTokenizer
    from safetensors import safe_open
    from sql_write import pack,batches as chunks
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+size)),local_files_only=True,trust_remote_code=False)
    v,x,o=verified_archive(m,w)
    dev=prompts()
    evalrows=pack(dev,tok,3936)
    order=[u for u,p in evalrows];length={u:len(p)for u,p in evalrows}
    parts=list(chunks(evalrows,64,32768,160))
    folder=outputdir(m,w,size,seed)
    results={};orders={}
    for k in arms:
        d,a,r=access(m,w,k,size,seed)
        audit=dict(job=d.name,key=sha(d/'complete.json'),wall=r['elapsed'],trained=r['trained'],
            peak=r['memory'],n=0,used=0,in_train=0,out_train=0,steps=a['steps'])
        if a['steps']:
            assert sha(loc(m,w,k))==r['corpus']and sha(d/'adapter.safetensors')==r['adapter']
            assert sha(d/'train.json')==r['trace']and max(r['begin'],r['end'])<.025
            history=read(d/'train.json')
            raw=corpus(m,w,k)
            data=tokenize(tok,raw)
            assert not {q[0]for q in data}&set(order)
            sample=batches(seed,len(data))
            assert history['steps']==sample and len(history['stats'])==a['steps']==len(sample)
            n=len(data)
            assert sorted([i for z in sample for i in z][:n])==list(range(n))
            orders[k]=sample
            with safe_open(d/'adapter.safetensors',framework='pt',device='cpu')as f:
                p=0
                for key in f.keys():
                    z=f.get_tensor(key)
                    assert 'lora_'in key and z.dtype==torch.float32 and torch.isfinite(z).all()
                    p+=z.numel()
                assert p==read(d/'environment.json')['tunable']
            for j,(indices,stats)in enumerate(zip(sample,history['stats'])):
                assert stats['lr']==adjust(j,len(sample),a['peak'])
                assert math.isfinite(stats['grad'])and 0.<stats['loss']<100
                assert stats['input']==sum(len(data[i][1])for i in indices)
                assert stats['output']==sum(len(data[i][2])for i in indices)
            audit.update(n=n,used=sum(map(len,sample)),in_train=sum(z['input']for z in history['stats']),
                out_train=sum(z['output']for z in history['stats']))
        records=[json.loads(line)for line in (d/'outputs.jsonl').open()]
        assert [z['uid']for z in records]==order
        cost=r['cost']
        assert cost['input']==sum(length.values())and cost['output']==sum(len(z['ids'])for z in records)
        assert cost['exhausted']==sum(not z['eos']for z in records)and cost['n']==len(order)
        q={};hist=collections.Counter()
        for z in records:
            u=z['uid'];assert z['inp']==length[u]
            ids=z['ids'];end=z['eos']
            assert 1<=len(ids)<=160 and ids.count(tok.eos_token_id)==int(end)
            if end:assert ids[-1]==tok.eos_token_id
            else:assert len(ids)==160
            text=tok.decode(ids[:-1]if end else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            assert text==z['response']
            s,h=parse(text,end);q[u]=s;hist[h]+=1
        audit.update(in_eval=cost['input'],out_eval=cost['output'],cut=cost['exhausted'])
        results[k]=dict(queries=q,stats=audit,forms=hist)
        print('verified',k,audit['job'],audit['n'],cost['input'],cost['output'],dict(hist),flush=True)
    assert orders.get('Bequal')==orders.get('Pequal')
    path=folder/'verified.json'
    assert not path.exists()
    print('sealed',write(path,dict(verifier=sha(Path(__file__)),arms=results)),flush=True)
if __name__=='__main__':replay(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
