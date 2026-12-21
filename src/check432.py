"""Replay demonstrations, training rows and token sequences before any decision can be graded."""
from model432 import FOLDS,learnset,proposals,files,tokenize,ROOT,OUT,load,contexts,name,study,sha,read,write
from split432 import fold,pairs,fixed,SEEDS,WAYS
from check423 import practice,scored
from panelverify import tokenizer,verify_model
import sys,os
def artifacts(s,k,way):return OUT/f'checked_{s}_{k}_{way}.json'
def pins(s):
    p=files(s)+[ROOT/'src'/(x+'.py')for x in ('exercisecheck','panelverify','check423','check432')]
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
def run(s,k,way):
    import torch
    torch.set_num_threads(2)
    k=int(k);tok=tokenizer(s);b=load(k,way)
    doc={};jobs={};arms='BDM'
    for v in arms:
        d,z=own(study(s,v,k,way),b,tok)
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
            if v!='B':num=practice(d,tok,study(s,v,k,way),b,t,tag,h)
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
    path=artifacts(s,k,way)
    assert not path.exists()
    print('public scores',s,k,write(path,dict(study=432,way=way,public=b.pub,release=b.release,files=pins(s),data=output,jobs=jobs)),flush=True)
def checked(s,k,way,b):
    z=read(artifacts(s,k,way))
    assert z['files']==pins(s)and z['public']==b.pub and z['release']==b.release
    for v,j in z['jobs'].items():
        d=ROOT/'runs'/j['job']
        assert sha(d/'complete.json')==j['key']
    return z['data']
if __name__=='__main__':run(*sys.argv[1:])

