"""Finite single-GPU inference. Each request has exactly 244 non-padded decisions."""
from cl_cube import *
from cl_delta_train import Pack,Reader,make_run,now,meta,restore,torch,argparse

@torch.no_grad()
def run(a):
    t=now()
    ds,m,s,k=a.ds,a.model,a.seed,a.task
    parent=source(ds,m,s,k);log=load(parent/'complete.json')
    assert log['adapter']==sha(parent/'adapter/adapter_model.safetensors')
    names=('cl_delta','cl_delta_train','cl_address','routes','reload','cl_service','cl_calendar','cl_recovery','cl_support_cube','cl_cube')
    out=make_run(f'cube_{ds}_{m}_{s}_{k}',a,[__file__,ROOT/'notes/155_cube_pre.md',*[ROOT/'src'/(x+'.py')for x in names]])
    assert all(sha(out/'code'/q)==sha(parent/'code'/q) for q in ('lmcore.py','cl_delta.py','cl_delta_train.py'))
    r=Reader(m,s,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    r.reset();restore(r,parent)
    c='new'
    test=Pack(r,probes(ds,s,c))
    assert test.describe()==log['test'][c]
    with np.load(parent/f'probe_{N}_{c}.npz')as z:
        chk=torch.cat([r.logits(x)for x,_ in test.batches()]).cpu().numpy().reshape(-1,5,3)
        gap=float(abs(chk-z['logits']).max())
        flips=int((chk.argmax(-1)!=z['logits'].argmax(-1)).sum())
    print('reload max',gap,'disagreements',flips,flush=True)
    assert gap<=.3
    costs={};probes_={'check':chk}
    for key in ('blank',*BLOCKS):
        b=now()
        rows=cases(ds,s,key)
        # Keep assignment sweeps for one example contiguous. Each key order has equal widths.
        p=Pack(r,rows,batch=M if key!='blank'else 64)
        if key!='blank':assert (np.ptp(p.width.reshape(CASES,M),1)==0).all()
        v=torch.cat([r.logits(x)for x,_ in p.batches()]).cpu().numpy().reshape(CASES,-1,3)
        assert v.shape==(CASES,1 if key=='blank'else M,3)and np.isfinite(v).all()
        costs[key]=dict(**p.describe(),elapsed=now()-b)
        probes_[key]=v
        print(key,v.shape,costs[key]['tokens'],round(costs[key]['elapsed'],2),flush=True)
        del p
    path=out/'queries.npz';np.savez(path,**probes_)
    n=sum(x['rows']for x in costs.values())
    assert n==CASES*(1+3*M) and r.counts['steps']==r.counts['train']==0
    assert r.counts['eval']==sum(v['tokens']for v in costs.values())+test.describe()['tokens']
    val=dict(ds=ds,model=m,seed=s,task=k,parent=parent.name,parent_hash=sha(parent/'complete.json'),
            sha=sha(path),population=fp(population(ds,s)),reload=gap,switches=flips,queries=costs,settings=n,
            total_s=now()-t,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',val)
    print('complete',out.name,val['total_s'],n,r.counts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model')
    p.add_argument('seed',type=int);p.add_argument('task',choices=CUBEARMS)
    run(p.parse_args())
