"""Train on the exact observed stream plus six counterfactual rows. No architecture change."""
from cl_transport import *
from cl_continue import prepared,assess,finish,Pack,torch,now,argparse,meta
from cl_transport_score import parent
from cl_delta import COHORTS

def update(a):
    prev,d=parent(a.ds,a.model,a.seed)
    h,data=schedule(a.ds,a.seed)
    assert fp(h)==d['log'] and fp(data)==d['board']
    if a.arm=='oracle':
        from cl_transport_score import gold
        target=np.eye(3)[gold(a.ds,a.seed,h,data)[0]]
    else:
        with np.load(prev/'targets.npz')as z:target=z[a.arm]
    assert target.shape==(AUG*N,3)and abs(target.sum(1)-1).max()<1e-7
    paths=[__file__,ROOT/'src/cl_transport.py',ROOT/'src/cl_transport_score.py',ROOT/'notes/131_transport_pre.md']
    name=f'transport_{a.ds}_{a.model}_{a.seed}_{a.arm}'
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
    p.add_argument('arm',choices=ARMS)
    update(p.parse_args())
