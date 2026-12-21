"""Recreate all student proposals and freeze the step-two solver using the teacher release."""
from train448 import *
from panelverify import tokenizer,verify_model
from schoollm import adjust
from schoolscore import execute
from retune import fit,deploy,possibilities
def location(a):return OUT/f'solver{a.size}{a.arm}_{a.seed}.json'
def doc(a):
    [p]=(ROOT/'runs').glob(name(a)+'_*/complete.json')
    return p
def bound(a,b):
    p=doc(a);d=p.parent;z=read(p)
    assert z['proof']==b.proof and d.name.endswith('_'+z['job'])
    assert read(d/'args.json')==vars(a)
    code=read(d/'hashes.json')
    assert all(sha(d/'code'/k)==v for k,v in code.items())
    assert code=={q.name:sha(q)for q in files(a.size)}
    return dict(job=z['job'],run=sha(p),public=b.proof,
        code={k:sha(ROOT/'src'/f'{k}.py')for k in ('replay448','panelverify','schoolscore','querybasis','sql_guard','exercisecheck')})
def reproduce(a,b):
    import torch
    from safetensors import safe_open
    tok=tokenizer(a.size)
    p=doc(a);d=p.parent;z=read(p);t=z['state']
    verify_model(tok,a.size,d,a.seed)
    m,x=contexts(b);rows,steps=examples(a,b,x)
    assert z['bank']==sha(d/'examples.json')and read(d/'examples.json')==dict(A=b.A,m=m)
    if a.arm!='F':
        assert t['trace']==sha(d/'train.json')and t['adapter']==sha(d/'adapter.safetensors')
        with safe_open(d/'adapter.safetensors',framework='pt',device='cpu')as f:
            n=0
            for k in f.keys():
                w=f.get_tensor(k);n+=w.numel()
                assert torch.isfinite(w).all()and w.dtype==torch.float32 and 'lora_'in k
            assert n==read(d/'environment.json')['tunable']
        trace=read(d/'train.json')
        assert trace['steps']==steps and len(trace['stats'])==len(steps)and max(t['before'],t['after'])<.025
        tokens=tokenize(tok,rows)
        for j,(batch,r)in enumerate(zip(steps,trace['stats'])):
            assert r['lr']==adjust(j,len(steps),a.peak)and math.isfinite(r['grad'])and 0<r['loss']<100
            assert r['input']==sum(len(tokens[h][1])for h in batch)and r['output']==sum(len(tokens[h][2])for h in batch)
        assert t['prompt']==sum(r['input']for r in trace['stats'])and t['completion']==sum(r['output']for r in trace['stats'])
    else:assert not t and not rows and not steps
    proposals=tasks(a,b,x)
    assert set(proposals)==set(z['calls'])
    data={}
    for k,q in proposals.items():
        y=z['calls'][k];f=d/(k+'.jsonl')
        assert sha(f)==y['sha']and y==read(d/(k+'.json'))
        data[k]=records(tok,f,q,y['cost'])
        print('checked',k,len(data[k]),flush=True)
    if a.arm=='F':
        for i,k in enumerate(TEACHER):
            data[k]={u:b.t['panel'][u]['docs'][i]for u in b.ids}
    return data
def local(b,body):
    sql={k:{u:d['sql']for u,d in rows.items()}for k,rows in body.items()}
    checks,calls=execute(dict(b.v,dev=b.ids),sql)
    meta={};fp={}
    for k in sql:
        meta[k]={u:list(checks[u][k][0])for u in b.ids}
        fp[k]={u:checks[u][k][1]for u in b.ids}
    return dict(data=body,meta=meta,fp=fp,calls=calls)
def panel(b,r,c):
    h='DG'+c;I=b.ids
    old=set(b.A)
    obs={};scores=[]
    for u in I:
        f=[r['fp'][v][u]for v in h]
        obs[u]=dict(docs=[r['data'][v][u]for v in h],eq=partition(f),meta=[r['meta'][v][u]for v in h])
        if u in old:
            assert win(b.t,u) is not None
            scores.append(partition(f+[win(b.t,u)]))
    P=features(b.e,I,obs)
    Q=np.array([u in old for u in I])
    assert [u for i,u in enumerate(I)if Q[i]]==b.A
    Y=possibilities(scores,np.ones(len(b.A),int))
    assert np.array_equal(P.valid[Q],Y.valid)and np.array_equal(P.eq[Q],Y.eq)
    B=NS(n=len(b.A),v='replay448',tag=tuple(h),x=P.x[Q],z=P.z[Q],t=Y)
    W=fit(B,'set')
    choice={p:np.where(P.valid.any(1),deploy(P,alg,model),-1).tolist()for p,alg,model in
        [('S','set',W),('V','vote',dict(rule='vote012'))]}
    assert choice['V']==[vote(obs[u])for u in I]
    for l in choice.values():assert all((j<0)==(max(obs[u]['eq'][0])<0)and(j<0 or obs[u]['eq'][0][j]>=0)for u,j in zip(I,l))
    return P,dict(fit=W,choose=choice)
def policies(a,b,r):
    if a.arm=='F':
        for i,v in enumerate(TEACHER):
            assert all(r['fp'][v][u]==b.t['fp'][u][i]and r['meta'][v][u]==b.t['panel'][u]['meta'][i]for u in b.ids)
    res={}
    for c in 'MH':
        P,h=panel(b,r,c)
        res[c]=h
        if a.arm=='F'and c=='H':assert h['choose']['V']==[b.t['choice'][u]for u in b.ids]
    return res
def verified(a,b,deep=False):
    r=read(location(a))
    assert r['provenance']==bound(a,b)
    if deep:
        w=policies(a,b,r['body'])
        for c in 'MH':
            assert w[c]['choose']==r['policies'][c]['choose']
            assert np.allclose(w[c]['fit']['w'],r['policies'][c]['fit']['w'],atol=1.e-4)
    return r
def solution(b,r,c,h):
    g='DG'+c
    tags=[g[i]if i>=0 else None for i in r['policies'][c]['choose'][h]]
    return {u:r['body']['fp'][v][u]if v is not None else None for u,v in zip(b.ids,tags)}
def kind(left,right):
    if left is None:return 'free'if right is not None else'empty'
    if right is None:return 'fallback'
    return 'same'if left[1]==right[1]else'disagree'
def choose(b,r,c,h):
    z=solution(b,r,c,h)
    types={u:kind(win(b.t,u),z[u])for u in b.ids}
    ans={u:z[u]if types[u]in ('free','disagree')else win(b.t,u)for u in b.ids}
    return types,ans
def run(s,v,k):
    import collections
    a=opts(s,v,k);b=load(s,a.seed)
    assert not location(a).exists()
    pr=bound(a,b)
    raw=reproduce(a,b)
    z=local(b,raw)
    r=dict(body=z,policies=policies(a,b,z),provenance=pr)
    for c,h in itertools.product('MH','SV'):
        t,y=choose(b,r,c,h)
        print('style',s,k,v+c+h,dict(collections.Counter(t[u]for u in b.U)),flush=True)
    print('solver',s,v,k,z['calls'],write(location(a),r),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
