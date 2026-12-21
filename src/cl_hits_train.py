"""Train and log a cache-backed agent. The interactive service and feedback are local to this script."""
from cl_hits import *
from cl_delta_train import Pack,Reader,meta,now,make_run,torch,restore,argparse
import csv
def load(p):return json.loads(p.read_text())

@torch.inference_mode()
def evaluate(r,p,out,h):
    r.net.eval()
    scores=[]
    t=now()
    for packed in p:
        scores.append(torch.cat([r.logits(x)for x,_ in packed.batches()]).cpu().numpy().reshape(len(db()),5,2))
    z=np.stack(scores)
    assert np.isfinite(z).all()
    path=out/('stage'+str(h)+'.npy')
    np.save(path,z)
    return z,dict(sha=sha(path),seconds=now()-t)

def batch_inputs(p):return next(p.batches())[0]
def run(a):
    s,m,k=a.seed,a.model,a.method
    start=now()
    code=[ROOT/'src'/('cl_'+t+'.py')for t in ('hits','hits_check','sgd_scan','delta','delta_train','world')]
    src=ROOT/'results/cl/sgd/checks.csv'
    assert sha(src)=='b4f0812dd5f50951b609806a604a3ff4e642d103276e38cf6be2278c1c071656'
    pre={(int(v['step']),v['arm']):v for v in csv.DictReader(open(src))if int(v['seed'])==s}
    out=make_run(f'hits_{m}_{s}_{k}',a,[__file__,*code,src,ROOT/'src/reload.py',ROOT/'src/routes.py',
                        ROOT/'notes/162_hits_pre.md',ROOT/'notes/162_hits_audit.md'])
    d=dict(seed=s,model=m,method=k,population=fp(db()),source=HASH,partition=fp(partition(s)),
           order=list(order(s)),eval={},train={})
    r=Reader(m,s,out,labels=[' N',' Y'],target='all',rank=8,lr=1e-4)
    if k!=WARM:
        f,=ROOT.glob(f'runs/hits_{m}_{s}_warm_*/complete.json')
        parent=f.parent
        prev=load(f)
        assert prev['population']==d['population'] and prev['partition']==d['partition']
        assert prev['adapter']==sha(parent/'adapter/adapter_model.safetensors')
        assert load(parent/'hashes.json')==load(out/'hashes.json')
        assert prev['source']==HASH
        restore(r,parent,as_initial=True)
        d.update(parent=parent.name,parent_hash=sha(f))
    r.reset()
    v=Pack(r,rehearsal(s,-1)[:B],B)
    d['check']=r.verify(batch_inputs(v))
    p=[Pack(r,questions(style),64)for style in range(2)]
    d['tests']=[u.describe()for u in p]
    if k!=WARM:
        assert prev['tests']==d['tests']
        z,d['eval']['pre']=evaluate(r,p,out,'pre')
        assert prev['eval']['-1']['sha']==sha(parent/'stage-1.npy')
        diff=np.max(abs(z-np.load(parent/'stage-1.npy')))
        assert diff<.2
        d['reload']=float(diff)
        print('reload',diff,'time',now()-start,flush=True)
    state={};trace=[]
    for h in ([-1]if k==WARM else range(3)):
        if h>=0:
            intake0=intake(s,h,k,z[0])
            assert not set(state)&set(intake0)
            state.update(intake0)
        rows=stream(s,h,k,state)
        train=Pack(r,rows,B)
        if h>=0 and k!='probe':
            assert train.fp==pre[h,k]['hash']
        t=now()
        print('train',h,train.describe(),t-start,flush=True)
        for i,(x,y)in enumerate(train.batches(),1):
            trace.append(r.step(x,y))
            if i==1 or i%96==0:print(h,i,torch.stack(trace[-min(96,i):]).mean(0).cpu().tolist(),now()-t,flush=True)
        assert i==(W if k==WARM else N)
        d['train'][str(h)]=dict(seconds=now()-t,**train.describe())
        z,d['eval'][str(h)]=evaluate(r,p,out,h)
        print('stage',h,'evaluated',now()-start,r.counts,flush=True)
    if k!=WARM:
        assert set(state)==set(ids(s,'B'))
        meta(out/'log.json',state)
        d['logs']=sha(out/'log.json')
    curve=torch.stack(trace).cpu().numpy()
    assert np.isfinite(curve).all() and curve.shape==(r.counts['steps'],2)
    np.save(out/'curve.npy',curve)
    assert r.counts['train']==sum(u['tokens']for u in d['train'].values())
    assert r.counts['eval']==len(d['eval'])*sum(u['tokens']for u in d['tests'])+v.describe()['tokens']
    r.save(out/'adapter')
    d.update(counts=r.counts,curve=sha(out/'curve.npy'),adapter=sha(out/'adapter/adapter_model.safetensors'),
             total_s=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',d)
    print('complete',out.name,d['total_s'],d['peak_mib'],flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('model');q.add_argument('seed',type=int,choices=SEEDS);q.add_argument('method',choices=(WARM,*ARMS))
    run(q.parse_args())
