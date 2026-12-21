"""One extra query per augmented row. Reuse the first of the cyclic probes for the other query."""
from cl_anchor import *
from cl_transport_read import Pack,Reader,meta,make_run,torch,now,argparse
from cl_transport_score import parent
from cl_address import load
from reload import restore

def cached(ds,m,s):
    items=list(ROOT.glob(f'runs/anchorlog_{ds}_{m}_{s}_*/complete.json'))
    assert len(items)==1
    prev=items[0].parent;d=load(items[0])
    assert d['hashes']['targets']==sha(prev/'targets.npz')
    return prev,d

def run(a):
    start=now()
    teacher,d=parent(a.ds,a.model,a.seed)
    assert sha(teacher/'teacher.npz')==d['hashes']['teacher']
    with np.load(teacher/'teacher.npz')as z:obs=z['cyclic'][:,0];blank=z['blank']
    prev=ROOT/'runs'/d['parent']
    assert sha(prev/'complete.json')==d['parent_hash']
    assert sha(prev/'adapter/adapter_model.safetensors')==load(prev/'complete.json')['adapter']
    paths=[ROOT/'src'/k for k in ['cl_delta.py','cl_delta_train.py','cl_transport.py','cl_address.py','routes.py','reload.py','cl_anchor.py','cl_transport_read.py','cl_transport_score.py']]
    out=make_run(f'anchorlog_{a.ds}_{a.model}_{a.seed}',a,[__file__]+paths+[ROOT/'notes/133_anchor_pre.md'])
    assert all(sha(out/'code'/k)==sha(teacher/'code'/k)for k in ('lmcore.py','cl_delta.py','cl_delta_train.py','cl_transport.py'))
    h,data=schedule(a.ds,a.seed)
    assert fp(h)==d['log']and fp(data)==d['board']
    r=Reader(a.model,a.seed,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    restore(r,prev,as_initial=True);r.reset();r.net.eval()
    prompts=unanimous(data,h)
    tr=Pack(r,[(v,0,'','live','all-default')for v in prompts],96)
    t=now()
    with torch.inference_mode():zref=torch.cat([r.logits(u)for u,_ in tr.batches()]).cpu().numpy()
    duration=now()-t
    assert np.isfinite(zref).all()
    ref=softmax(zref)
    target,diagnostics=evaluate_targets(data,h,ref,obs,blank)
    np.savez(out/'targets.npz',**target)
    np.savez(out/'diagnostics.npz',**diagnostics)
    stats=dict(model=a.model,dataset=a.ds,seed=a.seed,parent=d['parent'],parent_hash=d['parent_hash'],
        teacher=teacher.name,teacher_hash=sha(teacher/'complete.json'),log=fp(h),board=fp(data),
        extra=tr.describe(),extra_s=duration,counts=r.counts,device=r.device,
        hashes={k:sha(out/(k+'.npz'))for k in ('targets','diagnostics')},
        total_s=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',stats)
    print('complete',out.name,stats['counts'],stats['total_s'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    run(p.parse_args())
