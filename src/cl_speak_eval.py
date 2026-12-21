"""Collect ordinary, unconstrained calls from the same approved public probes."""
from cl_speak import *
from cl_open import init_lm,decode,now,torch,meta
from cl_full_train import init_lm as full
from lmcore import make_run
from reload import restore
import argparse
def run(a):
    m,s=a.model,a.seed
    t=now()
    dst=make_run(label(m,s),a,[__file__,PROOF,SETUP,ROOT/'notes/209_greedy_pre.md',
                 *[ROOT/'src'/(v+'.py')for v in ('cl_calls','cl_speak','cl_open','cl_full_train',
                     'cl_calls_train','cl_delta','routes','reload')]])
    task=docket(s);sealed=identity(s,task)
    assert sealed==loads(SETUP)[str(s)]
    queries=[q['prompt']for q in task]
    factory=full if m.endswith('full')else init_lm
    r=factory(m.removesuffix('full'),s,dst)
    eos=r.tok.eos_token_id
    report=dict(model=m,seed=s,proof=sha(SETUP),eos=eos,inputs=sealed,history={})
    for k,h in product(PHASES,(0,1)):
        name=k+str(h)
        src=folder(m,s,h,k)
        data=loads(src/'complete.json')
        assert (m,s,h,k)==tuple(data[tag]for tag in ('model','seed','h','stage'))
        assert data['adapter']==sha(src/'adapter/adapter_model.safetensors')
        assert data['probes']==sealed['source']and data['eos']==eos
        assert all(sha(dst/'code'/f)==sha(src/'code'/f)for f in ('lmcore.py','cl_calls.py','cl_open.py','reload.py'))
        previous=loads(src/'environment.json');current=loads(dst/'environment.json')
        assert all(previous[x]==current[x]for x in ('model','rank','tunable','target','readout','seed'))
        restore(r,src,as_initial=True);r.reset()
        t0=now()
        out,stats=decode(r,queries,batch=64,limit=56)
        assert len(out['words'])==len(out['ids'])==1600
        assert r.counts['train']==r.counts['steps']==0
        assert stats['truncated']==sum(eos not in z for z in out['ids'])
        save=dst/(name+'.json')
        meta(save,out)
        report['history'][name]=dict(stage=k,h=h,adapter=data['adapter'],parent=src.name,
                parent_sha=sha(src/'complete.json'),output=sha(save),seconds=now()-t0,
                counts=r.counts,cost=stats,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        print('checked',m,s,k,h,round(now()-t0,2),stats['truncated'],round(now()-t,1),flush=True)
    report['elapsed']=now()-t
    meta(dst/'complete.json',report)
    print('complete',dst.name,report['elapsed'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=METHODS)
    p.add_argument('seed',type=int,choices=SEEDS)
    run(p.parse_args())
