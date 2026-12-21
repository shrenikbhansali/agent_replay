"""Full-vocabulary sequential LoRA. Only the actual question, bulletin and one logged string enter training."""
from cl_world import *
from cl_world_score import report,short
from cl_open import *
from reload import restore
from lmcore import make_run
import argparse

def locate(model,seed,form,plan='warm',kind='world'):
    hits=list(ROOT.glob(f'runs/{kind}_{model}_{seed}_{form}_{plan}_*/complete.json'))
    assert len(hits)==1,(model,seed,form,plan,hits)
    return hits[0].parent
def read(p):return json.loads(p.read_text())
def run(args):
    seed,model,plan,form=args.seed,args.model,args.plan,args.form
    start=now()
    linked=form=='linked'
    name=f'world_{model}_{seed}_{form}_{plan}'
    paths=['src/cl_delta.py','src/cl_open.py','src/cl_world.py','src/cl_world_score.py','src/reload.py','notes/129_world_pre.md']
    out=make_run(name,args,[__file__]+[ROOT/a for a in paths])
    stats=dict(model=model,seed=seed,plan=plan,form=form,split=fp(split(seed)),source=SHA,eval={})
    meta(out/'split.json',split(seed))
    r=init_lm(model,seed,out)
    if plan!='warm':
        prev=locate(model,seed,form);p=read(prev/'complete.json')
        assert sha(prev/'adapter/adapter_model.safetensors')==p['adapter']
        assert stats['split']==p['split']
        for a in ('cl_world.py','cl_open.py','lmcore.py'):
            assert sha(prev/'code'/a)==sha(out/'code'/a)
        stats.update(parent=prev.name,parent_sha=sha(prev/'complete.json'))
        restore(r,prev,as_initial=True)
    r.reset()
    log=stream(seed,plan,linked)
    batch=B if plan=='warm'else 2*B
    pack=Packed(r,[x['text']for x in log],[x['y']for x in log],batch)
    stats['train']=dict(fp=fp(log),**pack.describe())
    print('train',stats['train'],'at',now()-start)
    stats['check']=check_lm(r,pack.data[0])
    if plan!='warm':
        # Verify logits on exactly the first 8 prompts of the parent including any historical answers.
        x=study(seed,'warm',linked)[:B]
        batch0=Packed(r,[v['text']for v in x],[v['y']for v in x],B).data[0]
        with torch.no_grad():
            init=causal(r,batch0,'eval')[0].cpu().numpy()
            error=float(abs(init-np.array(p['saved'])).max())
            stats['reload']=error
            print('reload discrepancy',error)
            assert error<.2
    t=now()
    curve=[]
    for i,data in enumerate(pack.data,1):
        curve.append(train_step(r,lambda:causal(r,data)[0].mean()))
        if i==1 or i%96==0:
            print('step',i,torch.stack(curve[-96:]).mean(0).cpu().tolist(),now()-t)
    assert i==W
    stats['train_s']=now()-t
    curve=torch.stack(curve).cpu().numpy()
    assert np.isfinite(curve).all()
    np.save(out/'curve.npy',curve)
    r.net.eval()
    with torch.no_grad():stats['saved']=causal(r,pack.data[0],'eval')[0].cpu().tolist()
    r.save(out/'adapter')
    stats.update(adapter=sha(out/'adapter/adapter_model.safetensors'),curve=sha(out/'curve.npy'))
    meta(out/'trained.json',stats)
    print('saved',stats['adapter'],now()-start)
    for c in COHORTS:
        t=now()
        rows=test(seed,c,linked)
        if plan!='warm':assert fp(rows)==p['eval'][c]['fp']
        raw,cost=decode(r,[x['text']for x in rows],batch=50,limit=20)
        runpath=out/('probe_'+c+'.json')
        meta(runpath,raw)
        scores=report(rows,raw['words'])
        stats['eval'][c]=dict(fp=fp(rows),sha=sha(runpath),stats=cost,score=scores,seconds=now()-t)
        print('eval',c,short(scores),'truncated',cost['truncated'],now()-start)
        meta(out/('summary_'+c+'.json'),stats['eval'][c])
    stats.update(total_s=now()-start,device=r.device,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',stats)
    print('complete',name,stats['total_s'],stats['train_s'],stats['counts'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('form',choices=['direct','linked'])
    p.add_argument('plan',choices=PLANS)
    run(p.parse_args())
