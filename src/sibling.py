"""370. Crossed replay of training exercises. Inputs are only the first six blocks of approvals."""
from exercise import ROOT,DATA,read,write,sha,SEED,inputs,files as prev,NS
from contextbank import D,public,hashed,records
from schoollm import save,decode,teach,verify,batches,tokenize
import sys,os,collections
N=4
OUT=D/'sibling370'
def name(s,h):return f'sibling370_{s}_{h}'
def files(s):return prev(s)+[ROOT/'src'/'sibling.py',ROOT/'notes'/'370_sibling_pre.md']
def args(s,h):
    assert s in ('1','7')and 0<=h<N
    return NS(size=s,held=h,seed=SEED,steps=108,rank=8,batch=16,peak=1.e-4,limit=160)
def folds():
    v=public();x=read(DATA)
    db={u:v['work'][u]['db']for u,q,l in x['examples']}
    count=collections.Counter(db.values())
    bins=[0]*N;assign={}
    for d in sorted(count,key=lambda d:(-count[d],hashed('370|'+d))):
        j=bins.index(min(bins))
        bins[j]+=count[d];assign[d]=j
    assert len(db)==2271 and len(assign)==111 and sorted(bins)==[567,568,568,568]
    return {u:assign[k]for u,k in db.items()}
def data(h):
    f=folds()
    examples=[a for a in records('D')if f[a[0]]!=h]
    requests={g:[a for a in inputs(g)if f[a[0]]in (h,(h+1)%N)]for g in 'DM'}
    assert 1703<=len(examples)<=1704 and 1135<=len(requests['D'])<=1136
    assert [u for u,q in requests['D']]==[u for u,q in requests['M']]
    return f,examples,requests
def run(s,h):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);start=now()
    a=args(s,h);d=make_run(name(s,h),a,files(s))
    r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    f,rows,q=data(h);c=tokenize(r.tok,rows)
    print('fold',h,len(c),len(q['D']),round(now()-start,1),flush=True)
    steps=batches(SEED,len(c),steps=a.steps,batch=a.batch)
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),source=sha(DATA),folds=write(d/'folds.json',f),begin=verify(r,c))
    hist=teach(r,c,steps,a.peak)
    out.update(end=verify(r,c),adapter=save(r,d/'adapter.safetensors'),trace=write(d/'train.json',dict(steps=steps,stats=hist)),
         trained=now()-start,job=os.environ['SLURM_JOB_ID'])
    meta(d/'trained.json',out)
    print('trained',s,h,round(out['trained'],1),flush=True)
    out['routes']={}
    for g in q:
        path=d/(g+'.jsonl')
        cost=decode(r,q[g],path,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(path))
        print('decoded',h,g,cost,flush=True)
    out.update(elapsed=now()-start,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,h,round(out['elapsed'],1),out['memory'],flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
