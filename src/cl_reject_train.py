"""Practice live decisions with no labels informative of the historical entry."""
from cl_reject import *
from cl_contract_loss import objective
from cl_alias import POOL,HIST,H,V,testset,SOURCE
from cl_alias_train import Pack,Reader,make_run,now,meta,restore,torch,argparse,directory,read
import numpy as np
def run(a):
    m,s,h,k=a.model,a.seed,a.history,a.arm
    start=now()
    src=directory(m,s,h,'other')
    base=load(src/'complete.json')
    assert (m,s,h,'other')==tuple(base[key]for key in ['model','seed','convention','stage'])
    assert base['adapter']==sha(src/'adapter/adapter_model.safetensors')and base['source']==SOURCE
    srcfiles=load(src/'hashes.json')
    inputs=[__file__,ROOT/'src/cl_reject.py',ROOT/'src/cl_reject_check.py',
            ROOT/'notes/188_reject_pre.md',ROOT/'notes/188_reject_audit.md',parent.PROOF,*[src/'code'/name for name in srcfiles if name!='lmcore.py'],
            ROOT/'src/cl_reopen.py',ROOT/'src/cl_contract.py',ROOT/'src/cl_contract_check.py',ROOT/'src/cl_contract_loss.py',ROOT/'src/cl_reopen_check.py',ROOT/'notes/182_reopen_pre.md',
            ROOT/'notes/182_reopen_audit.md',PROOF,logpath(s),ROOT/'notes/186_contract_pre.md',ROOT/'notes/186_contract_audit.md']
    if k!='solo':inputs.append(logA(s))
    assert all(sha(ROOT/'src'/name)==v for name,v in srcfiles.items()if name.endswith('.py'))
    out=make_run(name(m,s,h,k),a,inputs)
    assert srcfiles.items()<=load(out/'hashes.json').items()
    log,codes=exercises(s,k);q=spec(s,k)
    assert fp(codes.tolist())==q['book']
    books=torch.tensor(codes,device='cuda',dtype=torch.long)
    assert len(log)==total(k)==int(q['rows'])
    r=Reader(m,s,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    restore(r,src,as_initial=True)
    r.reset()
    w=size(k)
    one=Pack(r,log[:128*w],w);two=Pack(r,log[128*w:],w+8)
    from itertools import chain
    info=dict(model=m,seed=s,history=h,arm=k,parent=src.name,parent_sha=sha(src/'complete.json'),
        log=sha(logpath(s)),manifest=sha(PROOF),books=q['book'],train=dict(fp=fp(log),rows=len(log),tokens=int(one.width.sum()+two.width.sum()),first=one.describe(),last=two.describe()),eval={},timing={},
        check=r.verify(next(one.batches())[0]))
    assert info['train']['fp']==q['train']
    tests={}
    for c in ('A','B'):
        for mode in ('fallback','active'):
            key=c+'_'+mode
            p=Pack(r,testset(s,c,mode),V if mode=='active'else 96)
            assert p.fp==base['eval'][key]['fp']
            tests[key]=p
            info['eval'][key]=p.describe()
    print('ready',m,s,h,k,info['train'],now()-start,flush=True)
    trace=[];data={}
    begin=now();spent=0.
    for step,(x,y)in enumerate(chain(one.batches(),two.batches()),1):
        if step<=128:trace.append(r.step(x,y))
        else:trace.append(r.step(x,y,lambda z,t:objective(source_kind(k),books[step-129],z,t)))
        if step in STEPS:
            t=now()
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                for key,p in tests.items():data[str(step)+'_'+key]=read(r,p).reshape(H,-1,3)
            info['timing'][step]=now()-t
            spent+=now()-t
            print(step,torch.stack(trace[-32:]).mean(0).tolist(),now()-begin,flush=True)
    info['train_s']=now()-begin-spent
    assert r.counts['steps']==step==STEPS[-1] and r.counts['train']==info['train']['tokens']
    assert all(np.isfinite(z).all()for z in data.values())
    info['adapter_bytes']=r.save(out/'adapter')
    info['adapter']=sha(out/'adapter/adapter_model.safetensors')
    curve=torch.stack(trace).cpu().numpy()
    assert curve.shape==(STEPS[-1],2)and np.isfinite(curve).all()
    np.save(out/'curve.npy',curve)
    np.savez(out/'scores.npz',**data)
    info.update(counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20,curve=sha(out/'curve.npy'),
                scores=sha(out/'scores.npz'),total_s=now()-start)
    meta(out/'complete.json',info)
    print('complete',out.name,r.counts,info['total_s'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('seed',type=int,choices=SEEDS);p.add_argument('history',type=int,choices=HIST)
    p.add_argument('arm',choices=TYPES)
    run(p.parse_args())
