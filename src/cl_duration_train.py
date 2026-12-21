"""One private history, one model. Agents never receive one another's decisions."""
from cl_alias import *
from cl_delta_train import Pack,Reader,make_run,now,meta,restore,torch,argparse
import csv
def label(m,s,h,c,k):return f'duration_{m}_{s}_{h}_{c}_{k}'
def directory(m,s,h,c,k):
    if c>1:
        f,=ROOT.glob(f'runs/{label(m,s,h,c,k)}_*/complete.json')
        return f.parent
    f,=ROOT.glob(f'runs/{pilot(s,h,k)}_{m}_*/complete.json')
    return f.parent
@torch.no_grad()
def read(r,p):
    r.net.eval()
    z=torch.cat([r.logits(x)for x,_ in p.batches()]).cpu().numpy()
    assert z.shape==(len(p.rows),3)and np.isfinite(z).all()
    return z
def main(a):
    start=now()
    m,s,h,k=a.model,a.seed,a.convention,a.stage
    cycles=a.cycles
    sources=('cl_alias_train','cl_alias_screen','massive_data','cl_alias','cl_alias_check','cl_recovery','cl_address',
             'cl_delta','cl_delta_train','routes','reload')
    out=make_run(label(m,s,h,cycles,k),a,[__file__,*[ROOT/'src'/f'{u}.py'for u in sources],
                  ROOT/'notes/177_duration_pre.md',ROOT/'notes/165_alias_pre.md',ROOT/'notes/165_alias_screen.md',POOL/'proof.csv'])
    assert sorted(HIST)==list(range(4))
    q,=[r for r in csv.DictReader(open(POOL/'proof.csv'))if r['seed']==str(s)and r['h']==str(h)and r['k']==k]
    n=W if k==WARM else T
    rows=history(s,h,k)
    assert fp(rows)==q['fp']and len(rows)==int(q['rows'])
    r=Reader(m,s,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    info=dict(model=m,seed=s,convention=h,stage=k,source=SOURCE,cycles=cycles,proof=sha(POOL/'proof.csv'),eval={})
    prev=cycles-1 if k==WARM else cycles
    src=directory(m,s,h,prev,WARM)
    v=load(src/'complete.json')
    assert sha(src/'adapter'/'adapter_model.safetensors')==v['adapter']
    assert load(src/'hashes.json').items()<=load(out/'hashes.json').items()
    assert (m,s,h,WARM)==tuple(v[key]for key in ('model','seed','convention','stage'))
    assert v.get('cycles',1)==prev
    restore(r,src,as_initial=True)
    info.update(parent=src.name,parent_sha=sha(src/'complete.json'))
    r.reset()
    p=Pack(r,rows,len(rows)//n)
    info.update(train=p.describe(),check=r.verify(next(p.batches())[0]))
    print(k,info['train'],now()-start,flush=True)
    losses=[];b=now()
    for step,(x,y)in enumerate(p.batches(),1):
        losses.append(r.step(x,y))
        if step%144==0:print(step,torch.stack(losses[-144:]).mean(0).tolist(),now()-b,flush=True)
    assert step==n
    curve=torch.stack(losses).cpu().numpy()
    assert curve.shape==(n,2)and np.isfinite(curve).all()
    np.save(out/'curve.npy',curve)
    info.update(train_s=now()-b,curve=sha(out/'curve.npy'),adapter_bytes=r.save(out/'adapter'),
                adapter=sha(out/'adapter/adapter_model.safetensors'))
    del p
    z={}
    for c,t in product(('A','B'),('fallback','active')):
        key=c+'_'+t;b=now()
        p=Pack(r,testset(s,c,t),V if t=='active'else 96)
        if t=='active':assert (np.ptp(p.width.reshape(H,V),1)==0).all()
        rec=p.describe()
        assert rec['fp']==q[key]
        z[key]=read(r,p).reshape(H,-1,3)
        rec.update(seconds=now()-b)
        print(key,z[key].shape,rec['tokens'],rec['seconds'],flush=True)
        info['eval'][key]=rec
    np.savez(out/'scores.npz',**z)
    info.update(total_s=now()-start,scores=sha(out/'scores.npz'),counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',info)
    print('complete',out.name,info['total_s'],r.counts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('convention',type=int,choices=HIST)
    p.add_argument('cycles',type=int,choices=(2,3));p.add_argument('stage',choices=(WARM,'other'))
    main(p.parse_args())

