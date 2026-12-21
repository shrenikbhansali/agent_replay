"""Additional teacher reads used only in distillation controls for study 140."""
from cl_pair import *
from cl_catalog_read import predict,make_run,Reader,meta,now,torch,argparse,find,restore

def run(a):
    t=now()
    ds,s,m=a.ds,a.seed,a.model
    prev=find(ds,m,s)
    link=load(prev/'complete.json')
    assert link['adapter']==sha(prev/'adapter/adapter_model.safetensors')
    path,d=archive(ds,m,s)
    assert d['parent']==prev.name and sha(prev/'complete.json')==d['parent_hash']
    files=[ROOT/'src'/k for k in ['cl_pair.py','cl_catalog_read.py','cl_catalog.py','cl_catalog_cache.py','cl_transport.py','cl_anchor.py','cl_delta.py','cl_delta_train.py','cl_address.py','routes.py','reload.py']]
    out=make_run(f'pairteach_{ds}_{m}_{s}',a,[__file__]+files+[ROOT/'notes/140_pair_pre.md'])
    assert all(sha(out/'code'/k)==sha(prev/'code'/k)for k in ('lmcore.py','cl_delta.py','cl_delta_train.py'))
    ctx=context(ds,m,s)
    extra=rows_for(ctx,ds,s,'pair')
    r=Reader(m,s,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    restore(r,prev,as_initial=True)
    r.reset()
    obs={};stats={}
    for kind,text in soft_queries(extra).items():
        obs[kind],stats[kind]=predict(r,text,len(extra),kind,3)
    labels=aux_targets(extra,obs)
    for name,a0 in [('obs',obs),('target',labels)]:np.savez(out/(name+'.npz'),**a0)
    done=dict(ds=ds,model=m,seed=s,parent=prev.name,parent_hash=sha(prev/'complete.json'),archive=path.name,archive_hash=sha(path/'complete.json'),
        base=fp(ctx[0]),rows=fp(extra),queries=stats,counts=r.counts,
        device=r.device,total_s=now()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        hashes={k:sha(out/(k+'.npz'))for k in ['obs','target']})
    meta(out/'complete.json',done)
    print('finished',out.name,done['counts'],done['total_s'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    run(p.parse_args())
