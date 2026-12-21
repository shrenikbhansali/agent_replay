"""Probe one stored model without any feedback and without reading competing models."""
from cl_recovery import *
from cl_delta_train import Pack,Reader,make_run,now,meta,restore,torch,argparse
@torch.no_grad()
def probe(r,info):
    table=np.concatenate([DESIGN[k]for k in ('code3','code9')])
    cases=[substitute(x,d)for text in info['masked']for x in [inspect_prompt(text)]for d in table]
    rotation=[substitute(x,[(a+j)%3 for a in x[2]])for t in info['active']for x in [inspect_prompt(t)]for j in [1,2]]
    logits={};stats={}
    for k,arr,n in [('code',cases,12),('rotation',rotation,2),('negative',info['calibration'],2)]:
        t=now()
        p=Pack(r,[(x,0,'','query',k)for x in arr],96)
        z=torch.cat([r.logits(x)for x,_ in p.batches()]).reshape(-1,n,3).cpu().numpy()
        assert np.isfinite(z).all()
        logits[k]=z
        lengths=p.width.reshape(-1,n)
        if k!='negative':assert not np.any(np.ptp(lengths,axis=-1))
        stats[k]=dict(**p.describe(),widthsum=lengths.sum(0).tolist(),elapsed=now()-t)
        print(k,z.shape,stats[k]['tokens'],round(now()-t,2),flush=True)
        del p
    return logits,stats
def run(a):
    start=now()
    ds,m,s,k=a.ds,a.model,a.seed,a.task
    prev=source(ds,m,s,k);old=load(prev/'complete.json')
    assert old['adapter']==sha(prev/'adapter/adapter_model.safetensors')
    paths=['src/cl_delta.py','src/cl_address.py','src/cl_delta_train.py','src/reload.py','src/routes.py','src/cl_recovery.py','notes/144_recovery_pre.md']
    out=make_run(f'recovery_{ds}_{m}_{s}_{k}',a,[__file__]+[ROOT/p for p in paths])
    assert all(sha(out/'code'/q)==sha(prev/'code'/q) for q in ('lmcore.py','cl_delta.py','cl_delta_train.py'))
    meta0=dict(parent=prev.name,parent_hash=sha(prev/'complete.json'),model=m,seed=s,ds=ds,task=k)
    r=Reader(m,s,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    r.reset();restore(r,prev)
    for c in COHORTS:
        rows=probes(ds,s,c)
        p=Pack(r,rows)
        assert p.describe()==old['test'][c]
        with torch.no_grad(),np.load(prev/f'probe_{N}_{c}.npz')as z:
            control=torch.cat([r.logits(x)for x,_ in p.batches()]).cpu().numpy().reshape(-1,5,3)
            gap=float(abs(control-z['logits']).max())
            switch=int((control.argmax(-1)!=z['logits'].argmax(-1)).sum())
        print(c,'reload',gap,switch,flush=True);assert gap<=.3
        info=inputs(ds,s,c)
        data,description=probe(r,info)
        path=out/(c+'.npz')
        np.savez(path,**data,control=control)
        meta0[c]=dict(sha=sha(path),queries=description,info=inventory(info),gap=gap,switch=switch)
    meta0.update(counts=r.counts,total_s=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    assert r.counts['steps']==r.counts['train']==0
    meta(out/'complete.json',meta0)
    print('complete',out.name,meta0['total_s'],r.counts)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model')
    p.add_argument('seed',type=int);p.add_argument('task',choices=FULL)
    run(p.parse_args())
