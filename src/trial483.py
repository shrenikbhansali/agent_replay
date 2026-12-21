"""Reusable fixed-request generator with a strict receipt reader."""
from gen482 import ROOT,Path,reader,params,weights,sha,read,write,tok,SEEDS
import os,sys
def files():
    return [Path(__file__),ROOT/'env/zd.json',ROOT/'env/olmo7.json']+[ROOT/'src'/(n+'.py')for n in
         ('lmcore','schoollm','sql_write','train466','prompt481','moresamples','skill_prior','gen482','board466')]
def name(tag,a):return f'validated{tag}_{a.m}_{a.v}_{a.k}'
def run(tag,doc,items,paths,a):
    import torch
    from lmcore import now,make_run,meta
    from schoollm import loadweights,decode
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    assert len(set(p.name for p in paths))==len(paths)
    start=now();d=make_run(name(tag,a),a,paths);r=reader(a,d)
    p,key=weights(a);loadweights(r,p/'adapter.safetensors')
    out=d/'out.jsonl';cost=decode(r,items,out,a.batch,a.tokens,a.limit)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],panel=sha(doc),prior=sha(p/'complete.json'),adapter=key['adapter'],
                 output=sha(out),cost=cost,wall=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',receipt);print('done',receipt)
def check(tag,doc,items,paths,job,tr):
    from exercisecheck import records
    [f]=(ROOT/'runs').glob('validated'+tag+'_*_'+job+'/complete.json')
    d=f.parent;r=read(f);t=read(d/'args.json');a=params(t['m'],t['v'],t['k'])
    assert vars(a)==t and d.name==name(tag,a)+'_'+job and r['job']==job and r['panel']==sha(doc)
    env=read(d/'environment.json')
    assert env['model']==read(ROOT/'env'/(a.m+'.json'))and env['rank']==8 and env['target']=='full'and env['seed']==a.k
    p,key=weights(a)
    assert r['prior']==sha(p/'complete.json')and r['adapter']==key['adapter']
    pins=read(d/'hashes.json')
    assert pins=={q.name:sha(q)for q in paths}and all(sha(d/'code'/n)==s for n,s in pins.items())
    out=d/'out.jsonl';assert r['output']==sha(out)
    data=records(tr,out,items,r['cost'],a.batch,a.tokens,a.limit)
    return a,data,dict(source=d.name,digest=sha(f),cost=r['cost'],wall=r['wall'],peak=r['peak'])
def location(out,m,stage):
    assert m in ('olmo7','zd')and stage in ('one','all')
    return out/m/stage
def sources(paths):
    return {p.name:sha(p)for p in paths+[ROOT/'src/draftcheck.py',ROOT/'src/exercisecheck.py']}
def seal(tag,doc,pool,paths,d,m,stage,jobs):
    tr=tok(m);raw=sorted(pool.items());draws=SEEDS[:1]if stage=='one'else SEEDS
    assert len(jobs)==len(set(jobs))==2*len(draws)
    gen={};proof=[]
    for job in jobs:
        a,c,r=check(tag,doc,raw,paths,job,tr);k=a.v+str(a.k)
        assert k not in gen and a.m==m and a.k in draws
        gen[k]=c;proof.append(r);print('locked',k,r['source'],flush=True)
    assert sorted(gen)==sorted(v+str(k)for k in draws for v in 'DM')
    print('frozen',write(d/'seal.json',dict(files=sources(paths),proof=proof,digest=write(d/'responses.json',gen),
             actors=sorted(gen))))
def verify(d,paths):
    s=read(d/'seal.json')
    assert s['files']==sources(paths)and s['digest']==sha(d/'responses.json')
    assert all(sha(ROOT/'runs'/p['source']/'complete.json')==p['digest']for p in s['proof'])
    return s,read(d/'responses.json')
