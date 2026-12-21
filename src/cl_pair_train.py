"""Single decoder, all old examples once. Extra nondefault support while learning new services."""
from cl_pair_cache import *
from cl_continue import prepared,assess,finish,Pack,torch,now,argparse

def run(a):
    ds,s,m,k=a.ds,a.seed,a.model,a.method
    files=['cl_pair.py','cl_pair_cache.py','cl_catalog.py','cl_catalog_cache.py','cl_transport.py','cl_anchor.py']
    paths=[__file__]+[ROOT/'src'/n for n in files]+[ROOT/'notes/140_pair_pre.md']
    state=prepared(a,f'pair_{ds}_{m}_{s}_{k}',paths)
    r,out,stats,ev,t=state
    rows,targets,info=materialize(ds,m,s,k)
    if k!='mixed':
        prev,summary=archive(ds,m,s)
        assert summary['parent_hash']==stats['parent_hash']
        stats.update(origin=prev.name,origin_hash=sha(prev/'complete.json'))
    batch=2*B if k=='mixed'else 2*B+M
    tr=Pack(r,rows,batch)
    stats.update(method=k,extra=info,train=tr.describe(),targets=fp(targets.tolist()),test={v:u.describe()for v,u in ev.items()})
    assert len(rows)==batch*N==len(targets)
    print('train',stats['train'],now()-t)
    lab=torch.tensor(targets,dtype=torch.float32,device='cuda').reshape(N,batch,3)
    curve=[];elapsed=0.;start=now()
    for i,(x,y)in enumerate(tr.batches(),1):
        curve.append(r.step(x,y if k=='mixed'else lab[i-1]))
        if i%128==0:print('step',i,torch.stack(curve[-128:]).mean(0).cpu().tolist(),now()-t)
        if i in (N//2,N):
            elapsed+=now()-start;assess(state,i);start=now()
    assert i==N
    finish(state,elapsed,curve)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('method',choices=METHODS)
    run(p.parse_args())
