"""Verify the six treatments and all first, pre-task and final generations before reading references."""
from run503 import *
def root(m,o):
    assert m in MODELS and o in ORDERS
    return OUT/m/('order'+o)
def files():return paths()+[Path(__file__)]
def verify_one(m,o,job,tr,probes):
    from collections import Counter
    [f]=(ROOT/'runs').glob('storage503_*_'+job+'/complete.json')
    d=f.parent;doc=load(f)
    arg=load(d/'args.json');a=opts(m,arg['v'],o)
    assert vars(a)==arg and doc['job']==job and d.name==name(a)+'_'+job
    pins=load(d/'hashes.json')
    assert pins=={p.name:sha(p)for p in paths()} and all(sha(d/'code'/k)==h for k,h in pins.items())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{m}.json')and env['rank']==8 and env['seed']==a.k and env['target']=='full'
    trained=load(d/'trained.json')
    assert doc['receipt']==sha(d/'trained.json') and trained['trace']==sha(d/'trace.json') and trained['split']==sha(PANEL)
    rows,plan,banks=data(a,tr); assert hx(plan)==trained['plan']
    trace=load(d/'trace.json');validate(a,rows,plan,banks,trace)
    assert all(sha(d/f'stage{i+1}.safetensors')==s['weights']for i,s in enumerate(trace))
    assert doc['read']['gen']==sha(d/'decoded.jsonl')and len(doc['read']['log'])==16
    out=[];ncall=0
    with (d/'decoded.jsonl').open() as readerfile:
        for s in range(16):
            stage={};n=0;cuts=0
            for cap,part in groups(probes,o,s):
                for t,k,x in part:
                    j,u,v,ntok,z=json.loads(next(readerfile))
                    assert (j,u,v,ntok)==(s,t,k,len(x))and k not in stage
                    assert all(type(j)==int and 0<=j<len(tr)for j in z)
                    assert 1<=len(z)<=cap and tr.eos_token_id not in z[:-1]
                    stop=tr.eos_token_id==z[-1]
                    assert stop or len(z)==cap
                    txt=tr.decode(z,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    stage[k]=[txt,ntok,len(z),int(not stop)];n+=len(z);cuts+=int(not stop)
            assert doc['read']['log'][s]==dict(stage=s,calls=len(stage),tokens=n,capped=cuts)
            out.append(stage);ncall+=len(stage)
        assert ncall==1392 and not readerfile.read().strip()
    size={x['id']:len((x['prompt']+x['answer']).encode()) for examples in public(TRAIN).values()for x in examples}
    effort=[]
    for j,(t,l,r) in enumerate(plan):
        h=[key for step in r for key in step]
        fresh,extra=trace[j]['new'],trace[j]['extra']
        bill=lambda what:{z:sum(item[z]for item in what)for z in ('n','inp','out','padded')}
        effort.append(dict(policy=a.v,stage=j+1,task=t,unique=len(set(h)),resident_payload=sum(size[k]for k in set(h)),
             presentation_payload=sum(size[k] for k in h),steps=len(fresh),repeat_steps=len(extra),**bill(fresh),
             **{'repeat_'+k:v for k,v in bill(extra).items()}))
    counts=[Counter(k.split('-')[0] for z in s['extra']for k in z['keys'])for s in trace]
    return a.v,out,dict(job=job,receipt=sha(f),training=doc['receipt'],first=trace[0]['weights'],device=env['gpu'],train_s=trained['train'],
               eval_s=doc['read']['wall'],peak_train=trained['peak'],peak_eval=doc['peak'],bills=effort,history=hx(counts))
def seal(m,o,*jobs):
    assert len(jobs)==len(set(jobs))==len(IDS)
    tr=tok(m);probes=board(opts(m,'S',o),tr);pred={};proof={}
    for j in jobs:
        v,records,info=verify_one(m,o,j,tr,probes)
        assert v not in pred
        pred[v]=records;proof[v]=info
        print('verified',v,j,sum(x['repeat_n']for x in info['bills']),info['first'][:14],flush=True)
    assert set(pred)==set(IDS)
    check=lambda v:proof[v]['history']
    assert check('E')==check('K')and check('A')==check('B')==check('R')
    early={}
    for v in IDS:
        early[v]=[sum(pred[v][i][k][0]!=ref[0]for k,ref in pred['S'][i].items())for i in range(2)]
    print('early',early)
    for i in range(15):
        bill={k:proof[k]['bills'][i]for k in IDS}
        assert len({(x['inp'],x['out'],x['n'],x['padded'],x['steps'])for x in bill.values()})==1
        assert bill['E']['unique']==bill['R']['unique']==bill['K']['unique']==2*i
        assert bill['A']['unique']==bill['B']['unique']==bill['R']['repeat_n']
    dest=root(m,o)
    print(put(dest/'seal.json',dict(files={p.name:sha(p)for p in files()},early=early,proof=proof,
             pred=put(dest/'predictions.json',pred))))
def locked(m,o):
    d=root(m,o);s=load(d/'seal.json')
    assert s['files']=={p.name:sha(p)for p in files()} and s['pred']==sha(d/'predictions.json')
    return d,s,load(d/'predictions.json')
if __name__=='__main__':
    os.umask(0o077)
    seal(*sys.argv[1:])
