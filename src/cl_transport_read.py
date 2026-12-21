"""Generate previous-checkpoint targets with no intent labels and no held-out queries."""
from cl_transport import *
from cl_delta_train import Pack,Reader,meta,make_run,torch,now,argparse
from cl_address import find,load
from reload import restore

@torch.inference_mode()
def read(r,queries,count):
    result={};stats={}
    r.net.eval()
    for kind,text in queries.items():
        rows=[(s,0,'','query',kind)for s in text]
        batch=Pack(r,rows,96)
        t=now()
        raw=torch.cat([r.logits(x)for x,y in batch.batches()])
        assert torch.isfinite(raw).all()
        result[kind]=softmax(raw.cpu().numpy().reshape(count,-1,3))
        stats[kind]=dict(**batch.describe(),seconds=now()-t)
        print(kind,'rows',len(rows),'seconds',stats[kind]['seconds'])
    result['blank']=result['blank'][:,0]
    return result,stats

def run(a):
    start=now()
    prev=find(a.ds,a.model,a.seed)
    source=load(prev/'complete.json')
    assert source['adapter']==sha(prev/'adapter/adapter_model.safetensors')
    paths=[ROOT/'src'/k for k in ['cl_delta.py','cl_delta_train.py','cl_transport.py','cl_address.py','routes.py','reload.py']]
    out=make_run(f'teacher_{a.ds}_{a.model}_{a.seed}',a,[__file__]+paths+[ROOT/'notes/131_transport_pre.md'])
    assert all(sha(out/'code'/k)==sha(prev/'code'/k)for k in ('lmcore.py','cl_delta.py','cl_delta_train.py'))
    h,data=schedule(a.ds,a.seed)
    assert fp(h)==load(find(a.ds,a.model,a.seed,'other',REPLAY)/'complete.json')['train']['fp']
    r=Reader(a.model,a.seed,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    restore(r,prev,as_initial=True)
    r.reset()
    queries=readouts(data,h)
    p,detail=read(r,queries,len(data))
    t,aux=targets(data,h,p)
    assert set(t)==set(ARMS)-{'oracle'}
    np.savez(out/'teacher.npz',**p)
    np.savez(out/'targets.npz',**t)
    np.savez(out/'diagnostics.npz',**aux)
    d=dict(model=a.model,dataset=a.ds,seed=a.seed,parent=prev.name,parent_hash=sha(prev/'complete.json'),
           log=fp(h),board=fp(data),queries=detail,counts=r.counts,device=r.device,
           hashes={k:sha(out/(k+'.npz'))for k in ('teacher','targets','diagnostics')},
           total_s=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',d)
    print('complete',out.name,d['counts'],d['total_s'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    run(p.parse_args())
