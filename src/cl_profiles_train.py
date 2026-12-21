"""Learn explicit preferences before registering any default replies on B."""
from cl_profiles import *
from cl_horizon_train import update,read_log
from cl_delta_train import Pack,Reader,restore,now,make_run,torch,meta,argparse

@torch.inference_mode()
def probe(r,s,c,h,w,k,out,t0):
    rows=tests(s,c,h)
    r.net.eval()
    before=now()
    order=np.argsort([len(v[0].encode())for v in rows],kind='stable')
    p=Pack(r,[rows[j]for j in order],batch=40 if r.name=='olmo1'else 24)
    z=torch.cat([r.logits(x)for x,_ in p.batches()]).cpu().numpy()[np.argsort(order)].reshape(-1,2,6,2)
    assert np.isfinite(z).all()
    ids,f=basis(s,c,h)
    assert np.array_equal(p.label[np.argsort(order)].reshape(-1,2,6)[:,0,0],f)
    assert z.shape==(len(ids),2,6,2)
    path=out/(c+'_'+h+'.npz')
    np.savez(path,logits=z,ids=ids,flip=f)
    scores=decode_profiles(z,s,c,h,w,k)
    print(c,h,len(ids),{m:round(v*100,1)for m,v in scores['sym'].items()if m in ('D','M','F','J')},round(now()-t0,2),flush=True)
    return dict(fp=fp(rows),pack=p.describe(),raw=sha(path),scores=scores,seconds=now()-before)

def run(a):
    seed,m,k,w=a.seed,a.model,a.method,a.world
    assert (k,w)in BRANCHES
    start=now()
    code=[ROOT/'src'/('cl_'+t+'.py')for t in ('profiles','horizon','horizon_scan','horizon_count','horizon_train','delta','delta_train')]
    out=make_run(f'profiles_{m}_{seed}_{k}_{w}',a,[__file__,*code,ROOT/'src/reload.py',ROOT/'src/routes.py',
                        ROOT/'notes/152_profiles_pre.md',ROOT/'notes/152_profiles_audit.md'])
    d=dict(seed=seed,model=m,method=k,world=w,population=fp(pool()[0]),source=HASH,partition=fp(partition(seed)),tests={})
    r=Reader(m,seed,out,labels=[' A',' B'],target='all',rank=8,lr=1e-4)
    if k!='warm':
        f,=ROOT.glob(f'runs/profiles_{m}_{seed}_warm_0_*/complete.json')
        parent=f.parent
        old=read_log(f)
        assert old['population']==d['population']and old['partition']==d['partition']
        assert sha(parent/'adapter/adapter_model.safetensors')==old['adapter']
        assert read_log(parent/'hashes.json')==read_log(out/'hashes.json')
        restore(r,parent,as_initial=True)
        d.update(parent=parent.name,parent_hash=sha(f))
    r.reset()
    rows,width=stream(seed,k,w);train=Pack(r,rows,width)
    d['train']=train.describe()
    micro=8 if m=='olmo1'else 4
    assert width%micro==0
    print('train',d['train'],round(now()-start,2),flush=True)
    x=next(Pack(r,stream(seed,'warm',0)[0][:micro],micro).batches())[0]
    with torch.no_grad():
        r.net.eval()
        if k=='warm':d['check']=r.verify(x)
        else:
            diff=abs(r.logits(x).cpu().numpy()-np.array(old['saved'])).max()
            d['reload']=float(diff)
            assert diff<.3
    begin=now()
    trace=[]
    for t,(inputs,y)in enumerate(train.batches(),1):
        trace.append(update(r,inputs,y,micro))
        if t==1 or t%128==0:print(t,torch.stack(trace[-128:]).mean(0).cpu().tolist(),now()-begin,flush=True)
    assert t==N and r.counts['steps']==N and d['train']['tokens']==r.counts['train']
    arr=torch.stack(trace).cpu().numpy()
    assert np.isfinite(arr).all()
    np.save(out/'curve.npy',arr)
    d.update(train_s=now()-begin,micro=micro,curve=sha(out/'curve.npy'))
    r.net.eval()
    with torch.no_grad():d['saved']=r.logits(x).cpu().tolist()
    r.save(out/'adapter')
    d.update(adapter=sha(out/'adapter/adapter_model.safetensors'))
    meta(out/'trained.json',d)
    for c,h in product(COHORTS,VARIANTS):
        label=c+'_'+h
        z=probe(r,seed,c,h,w,k,out,start)
        if k!='warm':assert z['fp']==old['tests'][label]['fp']
        d['tests'][label]=z
    d.update(total_s=now()-start,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',d)
    print('complete',out.name,d['total_s'],d['counts'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int);p.add_argument('method');p.add_argument('world',type=int)
    run(p.parse_args())
