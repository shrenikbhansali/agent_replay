"""Share a reproducible second stage across experiments changing only the learning log."""
from cl_delta_train import *
from cl_address import find,load

def prepared(args,name,paths,source='warm',source_rep=0):
    t=now()
    code=[__file__]+[ROOT/'src'/p for p in ('cl_delta.py','cl_delta_train.py','cl_address.py','reload.py','routes.py')]+paths
    out=make_run(name,args,code)
    prev=find(args.ds,args.model,args.seed,source,source_rep)
    a=load(prev/'complete.json')
    assert a['adapter']==sha(prev/'adapter/adapter_model.safetensors')
    assert all(sha(out/'code'/p)==sha(prev/'code'/p)for p in ['lmcore.py','cl_delta.py','cl_delta_train.py'])
    r=Reader(args.model,args.seed,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    restore(r,prev,as_initial=True)
    r.reset()
    stats=dict(dataset=args.ds,seed=args.seed,model=args.model,device=r.device,parent=prev.name,parent_hash=sha(prev/'complete.json'),eval={})
    ev={k:Pack(r,probes(args.ds,args.seed,k))for k in COHORTS}
    assert all(ev[k].describe()==a['test'][k]for k in ev)
    with torch.no_grad(),np.load(prev/f'probe_{N}_old.npz')as z:
        r.net.eval()
        h=r.logits(next(ev['old'].batches())[0]).cpu().numpy()
        gap=abs(h-z['logits'].reshape(-1,3)[:len(h)]).max()
        stats['reload']=float(gap)
        assert gap<=.3,gap
        print('parent',prev.name,'reload',gap)
    return r,out,stats,ev,t
def assess(state,s,which=None):
    r,out,stats,ev,t=state
    start=now()
    line={}
    for k,pack in ev.items():
        if which is not None and k not in which:continue
        logits,gold,score=evaluate(r,pack)
        ids=[v[2]for v in pack.rows[::len(VIEWS)]]
        path=out/f'probe_{s}_{k}.npz'
        np.savez(path,logits=logits,gold=gold,ids=ids)
        line[k]=dict(sha=sha(path),score=score)
        print('step',s,k,*(round(100*score[key],2)for key in ('ordinary','F','R','all5')),'time',round(now()-t,2))
    line['seconds']=now()-start
    stats['eval'][str(s)]=line
    meta(out/f'step_{s}.json',line)
def finish(state,train_s,log,save=True):
    r,out,stats,ev,t=state
    curve=torch.stack(log).cpu().numpy()
    assert np.isfinite(curve).all()
    np.save(out/'curve.npy',curve)
    if save:
        r.save(out/'adapter')
        stats.update(adapter=sha(out/'adapter/adapter_model.safetensors'))
    stats.update(curve=sha(out/'curve.npy'),train_s=train_s,total_s=now()-t,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',stats)
    print('complete',out.name,stats['total_s'],train_s,r.counts)
def direct(state,rows,batch,checkpoints=(N//2,N),save=True):
    r,out,stats,ev,t=state
    tr=Pack(r,rows,batch)
    stats['train']=tr.describe()
    stats['test']={k:v.describe()for k,v in ev.items()}
    print('train',stats['train'],'time',now()-t)
    log=[];start=now();train_s=0.
    for i,(x,y)in enumerate(tr.batches(),1):
        log.append(r.step(x,y))
        if i%128==0:print('step',i,torch.stack(log[-128:]).mean(0).cpu().tolist(),now()-t)
        if i in checkpoints:
            train_s+=now()-start;assess(state,i);start=now()
    assert i==max(checkpoints)
    finish(state,train_s,log,save)
