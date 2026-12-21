"""Post-update, agent-only recovery. Cache, repair and measure with disjoint prompts."""
from cl_after import *
from cl_cube import cases,CASES,BLOCKS,M,population
from cl_delta_train import Pack,Reader,make_run,now,meta,restore,torch,argparse
@torch.no_grad()
def read(r,p):
    r.net.eval()
    ans=torch.cat([r.logits(x)for x,_ in p.batches()]).cpu().numpy()
    assert ans.shape==(len(p.rows),3)and np.isfinite(ans).all()
    return ans
def cache_for(ds,m,s):
    v,=ROOT.glob(f'runs/after_{ds}_{m}_{s}_cache_*/complete.json')
    return v.parent
def run(a):
    start=now()
    ds,m,s,k=a.ds,a.model,a.seed,a.method
    prev=source(ds,m,s,'other')
    old=load(prev/'complete.json')
    assert sha(prev/'adapter'/'adapter_model.safetensors')==old['adapter']
    files=['lmcore','reload','routes','cl_address','cl_delta','cl_delta_train','cl_catalog','cl_transport','cl_anchor','cl_calendar',
           'cl_service','cl_after','cl_after_check','cl_recovery','cl_support_cube','cl_cube']
    out=make_run(f'after_{ds}_{m}_{s}_{k}',a,[__file__,ROOT/'notes/164_after_pre.md',*[ROOT/'src'/f'{u}.py'for u in files[1:]]])
    assert all(sha(out/'code'/q)==sha(prev/'code'/q) for q in ('lmcore.py','cl_delta.py','cl_delta_train.py'))
    d=feed(ds,s);tabs=design_for(d,ds,s)
    log=dict(parent=prev.name,parent_hash=sha(prev/'complete.json'),ds=ds,seed=s,model=m,method=k,
        feed=fp(d),panels=fp(tabs['panels'].tolist()),queries={})
    r=Reader(m,s,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    restore(r,prev,as_initial=True);r.reset()
    r.net.eval()
    if k=='cache':
        ans={}
        for group in (['blank','panels',*GENERATED],['extra']):
            q=queries(ds,s,d,tabs,ans)
            for kind in group:
                p=Pack(r,q[kind],batch=96)
                z=read(r,p)
                ans[kind]=z
                desc=p.describe()
                desc.update(once=int(p.width[::3].sum())if kind=='extra'else desc['tokens'])
                log['queries'][kind]=desc
                print(kind,desc,now()-start,flush=True)
        np.savez(out/'cache.npz',**ans)
        log['cache_sha']=sha(out/'cache.npz')
    else:
        cp=cache_for(ds,m,s);h=load(cp/'complete.json')
        assert load(cp/'hashes.json')==load(out/'hashes.json')
        assert h['parent_hash']==log['parent_hash']and h['feed']==log['feed']and h['panels']==log['panels']
        assert sha(cp/'cache.npz')==h['cache_sha']
        with np.load(cp/'cache.npz')as bank:observed={u:bank[u]for u in needed(k)}
        if k in ('cad','greedy'):observed['extra']=np.repeat(observed['extra'][::3],3,axis=0)
        oracle=load(FEED/f'{ds}_{s}_oracle.json')['keys']if k=='oracle'else None
        rows=lessons(ds,s,d,tabs,observed,k,oracle)
        log.update(cache=cp.name,cache_hash=sha(cp/'complete.json'),requires=needed(k))
        train=Pack(r,rows,B)
        log['train']=train.describe()
        # Check restored parameters on training inputs only. Never open an evaluation prompt before fitting.
        log['check']=r.verify(next(train.batches())[0])
        print(k,log['train'],now()-start,flush=True)
        trace=[]
        b=now()
        for i,(x,y)in enumerate(train.batches(),1):
            trace.append(r.step(x,y))
            if i%64==0:print(i,torch.stack(trace[-64:]).mean(0).tolist(),now()-b,flush=True)
        assert i==STEPS
        log['train_s']=now()-b
        curve=torch.stack(trace).cpu().numpy()
        assert np.isfinite(curve).all()
        np.save(out/'curve.npy',curve)
        log.update(curve=sha(out/'curve.npy'),adapter_bytes=r.save(out/'adapter'),
                   adapter=sha(out/'adapter'/'adapter_model.safetensors'))
        outputs={}
        for h in COHORTS:
            test=probes(ds,s,h)
            p=Pack(r,[(v[0],0,*v[2:])for v in test])
            log['queries'][h]=p.describe()
            outputs[h]=read(r,p).reshape(-1,5,3)
        for h in ('blank',*BLOCKS):
            b=now()
            p=Pack(r,cases(ds,s,h),M if h!='blank'else 64)
            outputs[h]=read(r,p).reshape(CASES,-1,3)
            log['queries'][h]=p.describe()
            print(h,p.describe()['tokens'],now()-b,flush=True)
        log['population']=fp(population(ds,s))
        np.savez(out/'decisions.npz',**outputs)
        log['decisions']=sha(out/'decisions.npz')
    log.update(counts=r.counts,total_s=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',log)
    print('complete',out.name,log['total_s'],r.counts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model')
    p.add_argument('seed',type=int);p.add_argument('method',choices=('cache',*AFTER))
    run(p.parse_args())

