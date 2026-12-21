"""Read the model with and without its own intermediate output."""
from cl_bridge import *
from cl_directory_train import locate,record,read
from cl_open import init_lm,torch,meta,now
from reload import restore
from lmcore import make_run
import argparse
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('seed',type=int);p.add_argument('arm',choices=FORKS)
    a=p.parse_args()
    t0=now();m=a.model;s=a.seed;k=a.arm
    paths=['src/cl_delta.py','src/cl_world.py','src/cl_directory_scan.py','src/cl_directory.py','src/cl_directory_score.py',
           'src/cl_directory_train.py','src/cl_edition.py','src/cl_open.py','src/reload.py','src/cl_bridge.py','notes/154_bridge_pre.md']
    out=make_run(f'bridge_{m}_{s}_{k}',a,[__file__]+[ROOT/q for q in paths])
    parent=locate(m,s,k)
    d=read(parent/'complete.json');n='1'if k=='warm'else'3'
    assert d['history'][n]['adapter']==sha(parent/'adapter'/'adapter_model.safetensors')
    assert d['population']==fp(population())and d['source']==DIGEST
    assert all(sha(parent/'code'/f)==v and sha(out/'code'/f)==v for f,v in read(parent/'hashes.json').items()if f.endswith('.py'))
    r=init_lm(m,s,out)
    restore(r,parent,as_initial=True)
    r.reset()
    result=dict(model=m,seed=s,arm=k,source=DIGEST,population=fp(population()),parent=parent.name,
                parent_hash=sha(parent/'complete.json'),eval={})
    ev=result['eval']
    ev['keys'],keys=record(r,'keys',out,addresses())
    assert ev['keys']['fp']==d['history'][n]['eval']['keys']['fp']
    result['scores']={}
    for t in DATES:
        raw={}
        for q in CUES:
            tag=str(t)+'_'+q
            ev[tag],raw[q]=record(r,tag,out,prompted(s,t,q,keys))
        for kind in SYSTEMS:
            pred=response(s,t,kind,raw,keys)
            rows=list(score_case(s,t,pred,keys))
            stats={h:float(np.mean([v[h]for v in rows if v['style']=='familiar']))for h in ('key_match',*SCORES,'decoy')}
            result['scores'][str(t)+'_'+kind]=stats
            print(t,kind,*[round(100*stats[h],1)for h in ('D','F','R','J','edited','decoy')],round(now()-t0,2),flush=True)
    assert not r.counts['steps']and not r.counts['train']
    result.update(counts=r.counts,seconds=now()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',result)
    print(out.name,r.counts,flush=True)
