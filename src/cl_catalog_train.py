"""Train on the exact observed stream plus six counterfactual rows. No architecture change."""
from cl_catalog_cache import *
from cl_continue import prepared,assess,finish,Pack,torch,now,argparse,meta

def update(a):
    prev,d,h,data,target=get_rows(a.ds,a.model,a.seed,a.arm)
    paths=[__file__]+[ROOT/'src'/n for n in ('cl_catalog.py','cl_catalog_read.py','cl_catalog_cache.py','cl_catalog_score.py','cl_anchor.py','cl_transport.py')]+[ROOT/'notes/136_catalog_pre.md']
    name=f'catalog_{a.ds}_{a.model}_{a.seed}_{a.arm}'
    state=prepared(a,name,paths)
    r,out,stats,ev,t=state
    assert stats['parent']==d['parent']and stats['parent_hash']==d['parent_hash']
    steps=[];soft=[]
    for i in range(N):
        old=h[i*(B+REPLAY):(i+1)*(B+REPLAY)]
        q0=i*AUG
        steps.extend(old)
        soft.extend(np.eye(3)[[row[1]for row in old]])
        for j,x in enumerate(data[q0:q0+AUG],q0):
            reference=h[x['index']]
            # Pack requires an integer target. This placeholder is never consumed by the loss.
            steps.append((x['text'],-1,reference[2],'live','synthetic'))
            soft.append(target[j])
    labels=np.array(soft)
    b=B+REPLAY+AUG
    assert len(steps)==len(labels)==N*b
    assert np.allclose(labels.reshape(N,b,3)[:,:B+REPLAY].reshape(-1,3),np.eye(3)[[z[1]for z in h]])
    tr=Pack(r,steps,b)
    stats.update(teacher=prev.name,teacher_hash=sha(prev/'complete.json'),arm=a.arm,observed=fp(h),read=fp(data),
                 train=tr.describe(),test={k:v.describe()for k,v in ev.items()},soft=fp(labels.tolist()))
    print('train',stats['train'],now()-t)
    lab=torch.tensor(labels,dtype=torch.float32,device='cuda').reshape(N,b,3)
    curve=[];used=0.;start=now()
    for j,(x,_)in enumerate(tr.batches(),1):
        curve.append(r.step(x,lab[j-1]))
        if j%128==0:print('step',j,torch.stack(curve[-128:]).mean(0).cpu().tolist(),now()-t)
        if j in (N//2,N):
            used+=now()-start;assess(state,j);start=now()
    assert j==N
    finish(state,used,curve)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('arm',choices=CAT)
    update(p.parse_args())
