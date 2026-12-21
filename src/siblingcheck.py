"""370. Independent training and decoding replay. Only previously approved targets here."""
from exercisecheck import records,verify_model,alias,verified_archive,execute,partition
from sibling import ROOT,OUT,DATA,N,files,args,data,sha,read,write,SEED,name,batches,tokenize,folds
from contextbank import create
from schoollm import adjust
import sys,os,collections,numpy as np,math
def manifest(s):return OUT/f'siblings_{s}.json'
def paths(s):
    return files(s)+[DATA]+[ROOT/'src'/(h+'.py')for h in ('exercisecheck','siblingcheck','schoolscore','sql_guard','draftexec','draftcheck','contextbank')]
def frozen(s):
    t=read(manifest(s))
    assert t['files']=={p.name:sha(p)for p in paths(s)}
    return t
def verify(tok,s,h):
    import torch
    from safetensors import safe_open
    [p]=(ROOT/'runs').glob(name(s,h)+'_*/complete.json')
    d=p.parent;r=read(p);a=args(s,h)
    assert read(d/'args.json')==vars(a)and d.name.endswith('_'+r['job'])
    assert r['source']==sha(DATA)and r['adapter']==sha(d/'adapter.safetensors')and r['trace']==sha(d/'train.json')
    assert not r['cudnn']and max(r['begin'],r['end'])<.025
    assert all(r[k]==v for k,v in read(d/'trained.json').items())
    m=read(d/'hashes.json')
    assert m=={b.name:sha(b)for b in files(s)}and all(sha(d/'code'/k)==v for k,v in m.items())
    verify_model(tok,s,d)
    f,train,req=data(h)
    assert r['folds']==sha(d/'folds.json')and f==read(d/'folds.json')
    z=tokenize(tok,train)
    steps=batches(SEED,len(z),steps=a.steps,batch=a.batch);hist=read(d/'train.json')
    assert len(steps)==108 and hist['steps']==steps and len(hist['stats'])==108
    assert sorted([j for v in steps for j in v][:len(z)])==list(range(len(z)))
    assert len(z)==len(set(u for u,x,y in z))
    assert {u for u,x,y in z}=={u for u in f if f[u]!=h}
    for i,(js,t)in enumerate(zip(steps,hist['stats'])):
        assert t['lr']==adjust(i,len(steps),a.peak)and math.isfinite(t['grad'])and 0<t['loss']<100
        assert t['input']==sum(len(z[j][1])for j in js)and t['output']==sum(len(z[j][2])for j in js)
    with safe_open(d/'adapter.safetensors',framework='pt',device='cpu')as snap:
        n=0
        for k in snap.keys():
            u=snap.get_tensor(k)
            assert 'lora_'in k and u.dtype==torch.float32 and torch.isfinite(u).all()
            n+=u.numel()
        assert n==read(d/'environment.json')['tunable']
    result={}
    for g in req:
        b=r['routes'][g];t=d/(g+'.jsonl')
        assert b['output']==sha(t)
        result[g]=records(tok,t,req[g],b['cost'])
    ident=dict(run=d.name,key=sha(p),count=len(z),train=r['trained'],total=r['elapsed'],peak=r['memory'],
        **{k:sum(y[k]for y in hist['stats'])for k in ('input','output')},cost={g:y['cost']for g,y in r['routes'].items()})
    print('verified',s,h,len(z),len(result['D']),round(ident['total'],1),flush=True)
    return result,ident
def audit(s):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+s)),trust_remote_code=False,local_files_only=True)
    v,x,o=verified_archive('7',4);a=read(DATA);assert a==create()
    f=folds();db=v['work']
    records={y+g:{} for y in ('in','out')for g in 'DM'}
    jobs=[]
    for h in range(N):
        z,j=verify(tok,s,h);jobs.append(j)
        train={db[u]['db']for u,k in f.items()if k!=h}
        assert train.isdisjoint({db[u]['db']for u,k in f.items()if k==h})
        for g,r in z.items():
            for u,b in r.items():
                assert f[u]in (h,(h+1)%N)
                seen=f[u]!=h
                assert (db[u]['db']in train)==seen
                key=('in'if seen else'out')+g
                assert u not in records[key]
                records[key][u]=b
    assert all(set(r)==set(f)for r in records.values())
    q={key:{u:b['sql']for u,b in h.items()}for key,h in records.items()}
    q['old']={u:z for u,question,z in a['examples']}
    runs,count=execute(dict(v,dev=list(f)),q)
    book={};stats={}
    for u in f:
        meta,fp=zip(*(runs[u][k]for k in q))
        assert meta[-1][0]=='ok'
        book[u]=dict(meta=meta,eq=partition(fp))
    for j,k in enumerate(records):
        b=stats[k]=collections.Counter(alias(book[u]['eq'],j)for u in f)
        print('status',s,k,*[b[x]for x in ('approved','wrong','invalid','ambiguous')],flush=True)
    OUT.mkdir(exist_ok=True);t=manifest(s)
    assert not t.exists()
    print('frozen',s,write(t,dict(files={p.name:sha(p)for p in paths(s)},records=records,obs=book,keys=list(records),
        runs=jobs,calls=count,summary=stats,held=f)))
if __name__=='__main__':audit(sys.argv[1])
