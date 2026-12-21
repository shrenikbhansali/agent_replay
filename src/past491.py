"""Two inference passes from a committed earlier archive. This process has no grade access."""
from board491 import ROOT,DOC,OUT,load,sha,write,read,Path,os,sys
from train490 import check as new_adapter,files as training,SEEDS
from gen482 import reader,tok
from types import SimpleNamespace as NS
def args(m,v,k,job):
    k=int(k)
    assert k in SEEDS and v in ('L','W')and m in ('olmo7','zd')
    assert job.isdigit()and int(job)>0
    return NS(m=m,v=v,k=k,job=job,batch=48,tokens=24576,limit=160)
def name(a):return f'past491_{a.m}_{a.v}_{a.k}'
def source(a,full=False):return new_adapter(a.m,a.v,a.k,a.job,full=full)
def files():
    p=training()+[Path(__file__),DOC,ROOT/'src/board491.py',ROOT/'notes/491_pre.md',ROOT/'src/prompt481.py',
           ROOT/'src/train466.py',ROOT/'src/moresamples.py',ROOT/'src/sql_write.py',ROOT/'src/board487.py']
    assert len(p)==len({q.name for q in p})
    return p
def run(*argv):
    import torch
    from lmcore import now,make_run,meta
    from schoollm import loadweights,decode
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    start=now();a=args(*argv);doc=load()
    d=make_run(name(a),a,files());r=reader(a,d)
    prev,info=source(a);loadweights(r,prev/'adapter.safetensors')
    cost={};output={}
    for key,pool in doc['batches'].items():
        y=d/(key+'.jsonl')
        cost[key]=decode(r,sorted(pool.items()),y,a.batch,a.tokens,a.limit)
        output[key]=sha(y)
        print('done',key,cost[key],round(now()-start,1),flush=True)
    z=dict(job=os.environ['SLURM_JOB_ID'],board=sha(DOC),adapter=info['adapter'],receipt=sha(prev/'complete.json'),
           cost=cost,peak=torch.cuda.max_memory_allocated()/2**20,wall=now()-start,output=output)
    meta(d/'complete.json',z);print('done',z)
def sources():return {p.name:sha(p)for p in files()+[ROOT/'src/exercisecheck.py',ROOT/'src/draftcheck.py']}
def check(job,tr,expected):
    from exercisecheck import records
    [f]=(ROOT/'runs').glob('past491_*_'+job+'/complete.json')
    d=f.parent;r=read(f);t=read(d/'args.json')
    a=args(t['m'],t['v'],t['k'],t['job'])
    assert vars(a)==t and d.name==name(a)+'_'+job and r['job']==job and r['board']==sha(DOC)
    env=read(d/'environment.json')
    assert env['model']==read(ROOT/'env'/(a.m+'.json'))and env['rank']==8 and env['target']=='full'and env['seed']==a.k
    prev,info=source(a,True)
    assert r['receipt']==sha(prev/'complete.json')and r['adapter']==info['adapter']
    pins=read(d/'hashes.json')
    assert pins=={x.name:sha(x)for x in files()}and all(sha(d/'code'/n)==h for n,h in pins.items())
    assert set(r['cost'])==set(r['output'])==set(expected)
    q={}
    for key,pool in expected.items():
        y=d/(key+'.jsonl');assert r['output'][key]==sha(y)
        q[key]=records(tr,y,sorted(pool.items()),r['cost'][key],a.batch,a.tokens,a.limit)
    trace=read(prev/'train.json')
    counts={f:sum(step[f]for step in trace['stats'])for f in ('input','output','padded')}
    counts['order']=trace['steps']
    return a,q,dict(source=d.name,sha=sha(f),cost=r['cost'],wall=r['wall'],peak=r['peak']),counts
def place(m,stage):
    assert m in ('olmo7','zd')and stage in ('one','all')
    return OUT/m/stage
def seal(m,stage,jobs):
    d=place(m,stage);tr=tok(m);doc=load();raw=doc['batches']
    seeds=SEEDS[:1]if stage=='one'else SEEDS
    assert len(jobs)==len(set(jobs))==2*len(seeds)
    responses={};proof=[];costs={}
    for job in jobs:
        a,q,r,n=check(job,tr,raw);k=a.v+str(a.k)
        assert k not in responses and a.m==m and a.k in seeds
        responses[k]=q;proof.append(r)
        if n:costs[k]=n
        print('verified',k,r['source'],flush=True)
    assert sorted(responses)==sorted(v+str(k)for v in 'LW'for k in seeds)
    for k in seeds:
        for f in ('order','input','output'):assert costs['L'+str(k)][f]==costs['W'+str(k)][f]
    for v in costs.values():del v['order']
    print('sealed',write(d/'seal.json',dict(files=sources(),proof=proof,actors=sorted(responses),
          training=costs,dimensions=doc['stats'][m],digest=write(d/'responses.json',responses))))
def verified(m,stage):
    d=place(m,stage);s=read(d/'seal.json')
    assert s['files']==sources()and s['digest']==sha(d/'responses.json')
    assert all(sha(ROOT/'runs'/v['source']/'complete.json')==v['sha']for v in s['proof'])
    return s,read(d/'responses.json')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='seal':seal(*sys.argv[2:4],sys.argv[4:])
    else:run(*sys.argv[1:])
