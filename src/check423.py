"""Verify all-release inputs, fold separation, model traces, token counts, and recorded scores."""
from model423 import ROOT,OUT,FOLDS,load,contexts,learnset,proposals,tokenize,stepsizes,files,study,sha,name,read,write
from pair423 import fold,pairs,fixed,SEEDS
from panelverify import tokenizer,verify_model
from schoollm import adjust
import math,sys,os,numpy as np
def artifacts(s,k):return OUT/f'checked_{s}_{k}.json'
def pins(s):
    p=files(s)+[ROOT/'src'/(x+'.py')for x in ('exercisecheck','panelverify','check423')]
    return {f.name:sha(f)for f in p}
def own(a,b,tok):
    [p]=(ROOT/'runs').glob(name(a)+'_*/complete.json')
    d=p.parent;doc=read(p)
    assert read(d/'args.json')==vars(a)and d.name.endswith('_'+doc['job'])
    assert b.pub==doc['public']and b.release==doc['release']
    h=read(d/'hashes.json')
    assert h=={q.name:sha(q)for q in files(a.s)} and all(sha(d/'code'/k)==v for k,v in h.items())
    verify_model(tok,a.s,d,a.seed)
    assert set(doc['stages'])==set(FOLDS)
    return d,doc
def practice(d,tok,a,b,t,tag,step):
    import torch
    from safetensors import safe_open
    f=d/tag;assert max(step['before'],step['after'])<.025 and step['train']==sha(f/'train.json')
    assert step['adapter']==sha(f/'adapter.safetensors')
    with safe_open(f/'adapter.safetensors',framework='pt',device='cpu')as snap:
        n=0
        for key in snap.keys():
            r=snap.get_tensor(key)
            assert 'lora_'in key and r.dtype==torch.float32 and torch.isfinite(r).all()
            n+=r.numel()
        assert n==read(d/'environment.json')['tunable']
    g=read(f/'train.json');rows,q=learnset(a,b,t,tag)
    data=tokenize(tok,rows)
    assert g['steps']==q and len(q)==len(g['trace'])
    assert [u for u,x,y in rows]==t.A
    for j,(idx,z)in enumerate(zip(q,g['trace'])):
        assert z['lr']==adjust(j,len(q),a.peak)and math.isfinite(z['grad'])and 0<z['loss']<100
        assert z['input']==sum(len(data[i][1])for i in idx)
        assert z['output']==sum(len(data[i][2])for i in idx)
        assert z['padded']==sum((max(len(p)+len(y)for u,p,y in xs)-1)*len(xs)
                for xs in stepsizes([data[i]for i in idx]))
    assert all(sum(z[k]for z in g['trace'])==step[k+'s']for k in ['input','output'])
    return len(q)
def scored(k,x,spec,f):
    p=f/(k+'.json')
    assert spec['hash']==sha(p)
    meta=spec['info']
    assert meta['gap']<.035 and meta['rows']==len(x)
    assert meta['tokens']==sum(len(u)+len(y)for i,u,y in x)
    assert meta['padded']==sum((max(len(p)+len(y)for u,p,y in rows)-1)*len(rows)
        for rows in stepsizes(sorted(x,key=lambda r:len(r[1])+len(r[2])),tokens=14336))
    a=np.array(read(p),float)
    assert a.shape==(len(x),3)and np.isfinite(a).all()and np.all(a[:,0]<=1e-6)
    assert np.array_equal(a[:,1:],[[len(y),len(u)]for i,u,y in x])
    return a.reshape(-1,2,3).tolist()
def run(s,k):
    import torch
    torch.set_num_threads(2)
    k=int(k);tok=tokenizer(s);b=load(k)
    doc={};jobs={};arms='BDM'
    for v in arms:
        d,z=own(study(s,v,k),b,tok)
        doc[v]=(d,z);jobs[v]=dict(job=d.name,key=sha(d/'complete.json'),stages={})
    output={};K=set()
    for tag in FOLDS:
        t=contexts(b,tag)
        if tag!='full':
            assert set(t.V)<=set(b.A)and not K.intersection(t.V)
            assert {b.W[u]['db']for u in t.A}.isdisjoint({b.W[u]['db']for u in t.V})
            K.update(t.V)
        else:assert K==set(t.V).intersection(b.A)
        x={v:tokenize(tok,proposals(b,t,v))for v in 'DMX'}
        out={}
        for v in arms:
            d,z=doc[v];f=d/tag;h=z['stages'][tag]
            assert read(f/'done.json')==h
            assert sha(f/'ids.json')==h['bank']
            assert read(f/'ids.json')==dict(bank=t.A,test=t.V,demos=t.demos)
            if v!='B':num=practice(d,tok,study(s,v,k),b,t,tag,h)
            else:
                assert 'adapter'not in h and not(f/'train.json').exists()
                num=0
            assert set(h['scores'])==set(x)
            out[v]={key:scored(key,xx,h['scores'][key],f)for key,xx in x.items()}
            jobs[v]['stages'][tag]=dict(inputs=h.get('inputs',0),outputs=h.get('outputs',0),steps=num,
                tokens={key:item['info']['tokens']for key,item in h['scores'].items()},
                elapsed=h['elapsed'],peak=h['peak'])
            print('valid',s,k,tag,v,num,round(h['elapsed'],1),flush=True)
        output[tag]=dict(ids=t.V,score=out,bank=h['bank'])
    path=artifacts(s,k)
    assert not path.exists()
    print('public scores',s,k,write(path,dict(study=423,public=b.pub,release=b.release,files=pins(s),data=output,jobs=jobs)),flush=True)
def checked(s,k,b):
    z=read(artifacts(s,k))
    assert z['files']==pins(s)and z['public']==b.pub and z['release']==b.release
    for v,j in z['jobs'].items():
        d=ROOT/'runs'/j['job']
        assert sha(d/'complete.json')==j['key']
    return z['data']
if __name__=='__main__':run(*sys.argv[1:])

