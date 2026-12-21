"""Only generation and receipt verification. Supervision and generation orders can be crossed."""
from board487 import ROOT,DOC,OUT,load,sha,write,read,Path,os,sys
from train486 import check as new_adapter,files as training,SEEDS
from gen482 import reader,weights,tok
from types import SimpleNamespace as NS
def args(m,v,k,job='0'):
    k=int(k)
    assert k in SEEDS and v in ('F','S','M','D')and m in ('olmo7','zd')
    assert job.isdigit()and (int(job)>0)==(v in 'FS')
    return NS(m=m,v=v,k=k,job=job,batch=48,tokens=24576,limit=160)
def name(a):return f'order487_{a.m}_{a.v}_{a.k}'
def source(a,full=False):
    if a.v in 'FS':return new_adapter(a.m,a.v,a.k,a.job,full=full)
    return weights(a)
def files():
    files0=training()+[Path(__file__),DOC,ROOT/'src/board487.py',ROOT/'notes/487_pre.md',ROOT/'src/prompt481.py',
           ROOT/'src/train466.py',ROOT/'src/moresamples.py',ROOT/'src/sql_write.py']
    assert len(files0)==len({p.name for p in files0})
    return files0
def run(*argv):
    import torch
    from lmcore import now,make_run,meta
    from schoollm import loadweights,decode
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    start=now();a=args(*argv);doc=load()
    d=make_run(name(a),a,files());r=reader(a,d)
    prev,info=source(a);loadweights(r,prev/'adapter.safetensors')
    y=d/'out.jsonl';cost=decode(r,sorted(doc['pool'].items()),y,a.batch,a.tokens,a.limit)
    z=dict(job=os.environ['SLURM_JOB_ID'],board=sha(DOC),adapter=info['adapter'],receipt=sha(prev/'complete.json'),
           cost=cost,peak=torch.cuda.max_memory_allocated()/2**20,wall=now()-start,output=sha(y))
    meta(d/'complete.json',z);print('done',z)
def sources():return {p.name:sha(p)for p in files()+[ROOT/'src/exercisecheck.py',ROOT/'src/draftcheck.py']}
def check(job,tr,expected):
    from exercisecheck import records
    [f]=(ROOT/'runs').glob('order487_*_'+job+'/complete.json')
    d=f.parent;r=read(f);t=read(d/'args.json')
    a=args(t['m'],t['v'],t['k'],t['job'])
    assert vars(a)==t and d.name==name(a)+'_'+job and r['job']==job and r['board']==sha(DOC)
    env=read(d/'environment.json')
    assert env['model']==read(ROOT/'env'/(a.m+'.json'))and env['rank']==8 and env['target']=='full'and env['seed']==a.k
    prev,info=source(a,True)
    assert r['receipt']==sha(prev/'complete.json')and r['adapter']==info['adapter']
    pins=read(d/'hashes.json')
    assert pins=={x.name:sha(x)for x in files()}and all(sha(d/'code'/n)==h for n,h in pins.items())
    y=d/'out.jsonl';assert r['output']==sha(y)
    q=records(tr,y,expected,r['cost'],a.batch,a.tokens,a.limit)
    counts=None
    if a.v in 'FS':
        counts=[tuple(step[x]for x in ('input','output','padded'))for step in read(prev/'train.json')['stats']]
    return a,q,dict(source=d.name,sha=sha(f),cost=r['cost'],wall=r['wall'],peak=r['peak']),counts
def place(m,stage):
    assert m in ('olmo7','zd')and stage in ('one','all')
    return OUT/m/stage
def seal(m,stage,jobs):
    d=place(m,stage);tr=tok(m);doc=load();raw=sorted(doc['pool'].items())
    seeds=SEEDS[:1]if stage=='one'else SEEDS
    assert len(jobs)==len(set(jobs))==4*len(seeds)
    responses={};proof=[];costs={}
    for job in jobs:
        a,q,r,n=check(job,tr,raw);k=a.v+str(a.k)
        assert k not in responses and a.m==m and a.k in seeds
        responses[k]=q;proof.append(r)
        if n:costs[k]=n
        print('verified',k,r['source'],flush=True)
    assert sorted(responses)==sorted(v+str(k)for v in 'DMFS'for k in seeds)
    for k in seeds:assert costs['F'+str(k)]==costs['S'+str(k)]
    print('sealed',write(d/'seal.json',dict(files=sources(),proof=proof,actors=sorted(responses),
          dimensions=doc['stats'][m],digest=write(d/'responses.json',responses))))
def verified(m,stage):
    d=place(m,stage);s=read(d/'seal.json')
    assert s['files']==sources()and s['digest']==sha(d/'responses.json')
    assert all(sha(ROOT/'runs'/v['source']/'complete.json')==v['sha']for v in s['proof'])
    return s,read(d/'responses.json')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='seal':seal(*sys.argv[2:4],sys.argv[4:])
    else:run(*sys.argv[1:])
