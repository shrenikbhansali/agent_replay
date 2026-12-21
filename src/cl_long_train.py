"""Continuous optimization over a sequence of new services, with one trainable LoRA adapter."""
from cl_long import *
from cl_continue import prepared,assess,finish,Pack,torch,now,argparse,meta
from contextlib import contextmanager

@contextmanager
def frozen_read(r):
    # Use the initial weight tensors temporarily, preserving parameter identity and Adam state.
    moving=[a.detach().clone()for a in r.params]
    def assign(values):
        with torch.no_grad():
            for p,q in zip(r.params,values):p.copy_(q)
    assign(r.initial)
    try:yield
    finally:
        assign(moving)
        assert all(torch.equal(v,p)for v,p in zip(moving,r.params))
@torch.no_grad()
def consult(r,out,idx,parsed,method):
    r.net.eval()
    info,layout,_,_=parsed
    t=now()
    text=cat.prompts(info,layout,'panel')
    pack=Pack(r,[(x,0,'','read','probe')for x in text],72)
    def predict():
        raw=torch.cat([r.logits(x)for x,y in pack.batches()]).reshape(P,-1,3)
        assert torch.isfinite(raw).all()
        return cat.softmax(raw.cpu().numpy())
    if method in ('frozen','keepfrozen'):
        with frozen_read(r):probs=predict()
    else:probs=predict()
    path=out/f'reader_{idx}.npz'
    np.savez(path,panel=probs)
    return probs,dict(**pack.describe(),sha=sha(path),seconds=now()-t)
def run(a):
    ds,s,m,k,v=a.ds,a.seed,a.model,a.method,a.order
    paths=[__file__]+[ROOT/'src'/q for q in ['cl_long.py','cl_pair.py','cl_catalog.py','cl_catalog_cache.py','cl_transport.py','cl_anchor.py']]+[ROOT/'notes/141_long_pre.md']
    state=prepared(a,f'long_{ds}_{m}_{s}_{v}_{k}',paths)
    r,out,stats,ev,t=state
    old=training(ds,s,'warm');order=sequence(ds,s,v)
    stats.update(method=k,order=v,sequence=order,stages=[],test={c:q.describe()for c,q in ev.items()})
    previous=[];added=[];trace=[]
    total=0.
    for i,g in enumerate(order):
        current=incoming(ds,s,g,k)
        stage=dict(service=g,phase=i,raw=fp(current),past=fp(previous),prior=fp(added))
        more=[]
        if k in SYN:
            parsed=parse_log(ds,s,g,current)
            panel=None
            if k in READ:
                panel,stage['teacher']=consult(r,out,i,parsed,k)
            picks=select(ds,s,k,parsed,panel)
            more,canonical=synth(ds,s,g,k,current,parsed,picks)
            stage.update(generated=fp(more),canonical=fp(canonical),picks=picks)
        joint,w=make_step(ds,s,v,i,k,old,previous,added,current,more)
        tr=Pack(r,joint,w)
        stage['train']=tr.describe()
        print('arriving',i,g,'rows',len(joint),'tokens',stage['train']['tokens'],'time',now()-t)
        start=now()
        for j,(x,y)in enumerate(tr.batches(),1):
            trace.append(r.step(x,y))
        assert j==P
        last=(i+1)*P
        assert len(trace)==last==r.counts['steps']
        assert all(p in r.opt.state for p in r.params)
        stage['adam_step']=int(r.opt.state[r.params[0]]['step'].item())
        assert stage['adam_step']==last
        check=torch.stack(trace[-P:]).mean(0).cpu().tolist()
        stage['train_s']=now()-start;total+=stage['train_s']
        print('stage',i,'loss/grad',check,'steps',last,'time',now()-t)
        previous+=current;added+=more
        name='adapter'if i+1==len(order)else f'adapter_{i}'
        r.save(out/name)
        stage['adapter']=sha(out/name/'adapter_model.safetensors')
        assess(state,last)
        stats['stages'].append(stage);meta(out/'partial.json',stats)
    stats['adapter']=stats['stages'][-1]['adapter']
    finish(state,total,trace,save=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('order',choices=ORD);p.add_argument('method',choices=METHODS)
    run(p.parse_args())

