"""Replay training order, token counts, manifests, and parse public model outputs."""
from model420 import ROOT,HERE,PLAN,read,write,sha,NS,load,train,tasks,SEEDS,files,batches,tokenize,ways,args,name
from work420 import create,parse
from panelverify import tokenizer,verify_model
from schoollm import adjust
import json,sys,math
def target(s,k):return HERE/f'checked_{s}_{k}.json'
def marks(s):
    ps=files(s)+[ROOT/'src'/(p+'.py')for p in ['check420','panelverify','exercisecheck']]+[PLAN]
    return {p.name:sha(p)for p in ps}
def checked(s,k):
    z=read(target(s,k))
    assert z['marks']==marks(s)
    return z
def proposals(tok,f,text,p,cost):
    from sql_write import pack,batches as chunks
    z=pack(text,tok,4096-160)
    rows=[json.loads(q)for q in f.open()]
    assert len(rows)==len(z)==cost['n']==1973
    assert [t['uid']for t in rows]==[u for u,x in z]and len({u for u,x in z})==len(z)
    assert sum(len(x)for u,x in z)==cost['input']and sum(len(t['ids'])for t in rows)==cost['output']
    assert sum(not t['eos']for t in rows)==cost['exhausted']
    uncut=0;i=0
    for j,b in enumerate(chunks(z,64,32768,160)):
        uncut+=len(b)*(len(b[-1][1])+max(len(q['ids'])for q in rows[i:i+len(b)]))
        i+=len(b)
    assert i==len(z)and uncut==cost['uncut']and j<100
    out={}
    for (u,x),t in zip(z,rows):
        y=t['ids'];end=t['eos']
        assert t['inp']==len(x)and len(y)<=160 and y.count(tok.eos_token_id)==int(end)
        if end:assert y[-1]==tok.eos_token_id
        else:assert len(y)==160
        msg=tok.decode(y[:-1]if end else y,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        assert msg==t['response']
        pred=parse(p['work'][u],msg)if end else None
        out[u]=[pred,len(x),len(y),end]
    return out
def verify_run(tok,p,s,v,k):
    import torch
    from safetensors import safe_open
    a=args(s,v,k)
    [f]=(ROOT/'runs').glob(name(a)+'_*/complete.json');d=f.parent;r=read(f)
    assert read(d/'args.json')==vars(a)and d.name.endswith('_'+r['job'])
    assert not r['cudnn']and r['corpus']==sha(PLAN)
    h=read(d/'hashes.json');assert h=={q.name:sha(q)for q in files(s)}
    assert all(sha(d/'code'/t)==z for t,z in h.items())
    assert all(r[g]==t for g,t in read(d/'trained.json').items())
    verify_model(tok,s,d,k)
    assert r['adapter']==sha(d/'adapter.safetensors')and r['trace']==sha(d/'train.json')
    assert max(r['begin'],r['end'])<.025
    with safe_open(d/'adapter.safetensors',framework='pt',device='cpu')as snap:
        n=0
        for h in snap.keys():
            x=snap.get_tensor(h)
            assert 'lora_'in h and x.dtype==torch.float32 and torch.isfinite(x).all()
            n+=x.numel()
        assert n==read(d/'environment.json')['tunable']
    z=tokenize(tok,train(p,v));steps=batches(a.seed,len(z),steps=a.steps,batch=a.batch)
    hist=read(d/'train.json')
    assert hist['steps']==steps and len(z)==995 and len(steps)==len(hist['stats'])==187
    order=[i for r0 in steps for i in r0]
    assert all(sorted(order[j*995:j*995+995])==list(range(995))for j in range(3))
    for j,(ix,row)in enumerate(zip(steps,hist['stats'])):
        assert row['lr']==adjust(j,len(steps),a.peak)and math.isfinite(row['grad'])and 0<=row['loss']<100
        assert row['input']==sum(len(z[i][1])for i in ix)and row['output']==sum(len(z[i][2])for i in ix)
    assert set(ways(k))==set(r['routes'])
    body={}
    for g,(u,se)in ways(k).items():
        o=r['routes'][g];path=d/(g+'.jsonl')
        assert o['base']==u and o['seed']==se and o['output']==sha(path)
        q=proposals(tok,path,tasks(p,u),p,o['cost'])
        if u!=g:assert all(q[i][1]==body[v+'.'+u][i][1]for i in q)
        body[v+'.'+g]=q
        print('verified',s,k,v,g,sum(x[0]is not None for x in q.values()),flush=True)
    cost={k:sum(row[k]for row in hist['stats'])for k in ('input','output','padded')}
    cost.update(job=d.name,source=sha(f),trained=r['trained'],wall=r['elapsed'],peak=r['memory'],routes=r['routes'])
    return body,cost,[(u,y)for u,x,y in z],steps
def run(s,k):
    k=int(k);tok=tokenizer(s);p=load()
    assert create()==p
    a,x,one,X=verify_run(tok,p,s,'D',k)
    b,y,two,Y=verify_run(tok,p,s,'M',k)
    assert one==two and X==Y and x['output']==y['output']
    print('frozen',s,k,write(target(s,k),dict(marks=marks(s),body={**a,**b},cost=dict(D=x,M=y))))
if __name__=='__main__':run(*sys.argv[1:])
