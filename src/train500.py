"""Sequential supervised replay. Never loads any diagnostic prompt or target."""
# Load the runtime's ICU dependency before CUDA chooses libstdc++.
import sqlite3
from panel500 import (ROOT,OUT,ROWS,STUDY,Path,tok,encode,target,load,public,pin,hx,put,sha,
    TASKS,MODELS,ORDERS,os,json)
from types import SimpleNamespace as NS
import math,sys
NAMES=('S','E1','E10','C10')
def files():
    return [Path(__file__),ROOT/'notes/500_pre.md',STUDY,*(ROOT/'src'/f'{x}.py'for x in
           ('trace499','panel500','lmcore','schoollm')),*(ROOT/f'env/{m}.json' for m in MODELS)]
def opts(m,v,o):
    assert m in MODELS and v in NAMES and o in ORDERS
    return NS(m=m,v=v,o=o,k=7019,rank=8,lr=.0001,batch=16)
def name(a):return f'sequence500_{a.m}_{a.v}_{a.o}'
def reader(a,d):
    from lmcore import Reader
    r=Reader(a.m,a.k,d,labels=(' no',' yes')if a.m=='olmo7'else('No','Yes'),target='full',rank=a.rank,lr=a.lr)
    r.reset()
    return r
def corpus(a,tr):
    train=public(ROWS);desc=load(STUDY)
    assert desc['order'][a.o]==list(ORDERS[a.o])
    rows={}
    for t in TASKS:
        lst=train[t]
        u=encode(tr,lst);v=target(tr,lst)
        assert hx([u,v])==desc['datasets'][t][a.m]['train_key']and len(lst)==200
        for x,(p,_),(y,_)in zip(lst,u,v):
            k=x['id'];assert k.startswith(t+':')and k not in rows
            rows[k]=(k,p,y)
    assert len(rows)==1600
    return rows
def schedule(a,rows):
    by={t:[k for k in rows if k.startswith(t+':')]for t in TASKS}
    order=ORDERS[a.o]
    def perm(lst,s):return sorted(lst,key=lambda k:hx([a.k,s,k]))
    def chunks(lst):
        return [lst[i:i+a.batch]for i in range(0,len(lst),a.batch)]
    stages=[]
    for i,t in enumerate(order):
        new=perm(by[t],'new')
        if a.v in ('E10','E1'):
            n=2 if a.v=='E1'else 20
            block=sum([perm(by[u],'retain')[:n]for u in order[:i]],[])
            assert not set(new)&set(block)
        elif a.v=='C10':block=perm(by[t],'repeat')[:20*i]
        else:block=[]
        assert len(block)==len(set(block))==i*{'S':0,'E1':2,'E10':20,'C10':20}[a.v]
        stages.append((t,chunks(new),chunks(perm(block,'block'+t))))
    return stages
def batchcost(rows):
    from schoollm import stepsizes
    packs=list(stepsizes(sorted(rows,key=lambda x:len(x[1])+len(x[2])),tokens=3584))
    w=lambda x:len(x[1])+len(x[2])-1
    return dict(n=len(rows),inp=sum(len(v[1])for v in rows),out=sum(len(v[2])for v in rows),
                padded=sum(len(batch)*max(map(w,batch))for batch in packs))
def learn(r,rows,steps,a):
    import torch
    from schoollm import adjust,stepsizes,supervise
    if not steps:return []
    # Preserve the adapter. Only the optimizer is new.
    r.opt=None
    r.opt=torch.optim.AdamW(r.params,lr=a.lr,weight_decay=.01,fused=True)
    r.net.train()
    log=[]
    for j,keys in enumerate(steps):
        items=[rows[k]for k in keys]
        cost=batchcost(items)
        l=adjust(j,len(steps),a.lr)
        for group in r.opt.param_groups:group['lr']=l
        r.opt.zero_grad(set_to_none=True)
        total=0;seen=0
        for group in stepsizes(sorted(items,key=lambda x:len(x[1])+len(x[2])),tokens=3584):
            loss,n=supervise(r,group);seen+=n
            (loss/cost['out']).backward()
            total+=loss.detach()
        grad=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        assert math.isfinite(grad)and seen==cost['padded']
        r.opt.step()
        log.append(dict(keys=keys,loss=float(total/cost['out']),lr=l,grad=grad,**cost))
    r.opt.zero_grad(set_to_none=True)
    return log
def check(rows,plan,traces,a):
    from schoollm import adjust
    assert len(traces)==len(plan)==8
    for (t,first,second),s in zip(plan,traces):
        assert t==s['task']
        for group,steps in zip(('new','extra'),(first,second)):
            assert len(s[group])==len(steps)
            for j,(rec,keys)in enumerate(zip(s[group],steps)):
                assert rec['keys']==keys and rec['lr']==adjust(j,len(steps),a.lr)
                assert math.isfinite(rec['loss'])and math.isfinite(rec['grad'])
                cost=batchcost([rows[k]for k in keys])
                assert all(rec[k]==v for k,v in cost.items())
def run(*args):
    import torch
    from lmcore import now,make_run,meta
    from schoollm import save,verify
    torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
    start=now();a=opts(*args)
    d=make_run(name(a),a,files())
    r=reader(a,d)
    rows=corpus(a,r.tok);plan=schedule(a,rows)
    traces=[]
    # Verify an empty, newly initialized adapter on current-task rows only.
    sample=[rows[k]for k in plan[0][1][0]]
    first=verify(r,sample)
    for i,(t,left,right) in enumerate(plan):
        tic=now()
        init=learn(r,rows,left,a);extra=learn(r,rows,right,a)
        elapsed=now()-tic
        key=save(r,d/f'stage{i+1}.safetensors')
        traces.append(dict(task=t,new=init,extra=extra,weights=key,train_s=elapsed))
        print('stage',i+1,t,len(init),len(extra),round(elapsed,1),round(now()-start,1),key[:14],flush=True)
    check(rows,plan,traces,a)
    doc=dict(trace=put(d/'trace.json',traces),job=os.environ['SLURM_JOB_ID'],panel=sha(STUDY),schedule=hx(plan),verify=first,
       wall=now()-start,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',doc);print('complete',doc)
def receipt(job,tr=None):
    [f]=(ROOT/'runs').glob('sequence500_*_'+job+'/complete.json')
    d=f.parent;result=load(f);arg=load(d/'args.json')
    a=opts(arg['m'],arg['v'],arg['o'])
    assert arg==vars(a) and d.name==name(a)+'_'+job and result['job']==job
    assert result['panel']==sha(STUDY) and result['trace']==sha(d/'trace.json')
    pins=load(d/'hashes.json')
    assert pins=={p.name:sha(p)for p in files()}and all(sha(d/'code'/p)==h for p,h in pins.items())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{a.m}.json')and env['rank']==a.rank and env['seed']==a.k and env['target']=='full'
    records=load(d/'trace.json')
    assert [q['task'] for q in records]==list(ORDERS[a.o])
    assert all(sha(d/f'stage{i+1}.safetensors')==q['weights']for i,q in enumerate(records))
    if tr is not None:
        rows=corpus(a,tr);plan=schedule(a,rows)
        assert hx(plan)==result['schedule']
        check(rows,plan,records,a)
    return d,a,records
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
