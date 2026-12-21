"""Read the final directory learner on questions that differ in just the edition."""
from cl_edition import *
from cl_directory_train import locate,record,read
from cl_open import init_lm,torch,meta,now
from reload import restore
from lmcore import make_run
import argparse
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('seed',type=int);p.add_argument('arm',choices=CONTROLS)
    a=p.parse_args()
    t0=now();m=a.model;s=a.seed;k=a.arm
    paths=['src/cl_delta.py','src/cl_world.py','src/cl_directory_scan.py','src/cl_directory.py','src/cl_directory_score.py',
           'src/cl_directory_train.py','src/cl_edition.py','src/cl_open.py','src/reload.py','notes/149_edition_pre.md']
    out=make_run(f'edition_{m}_{s}_{k}',a,[__file__]+[ROOT/q for q in paths])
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
    def disagreement(code,new):
        f=parent/n/(code+'.json')
        assert sha(f)==d['history'][n]['eval'][code]['sha']
        old=read(f)['words']
        assert len(old)==len(new)
        return sum(a!=b for a,b in zip(new,old))/len(old)
    result['key_diff']=disagreement('keys',keys)
    tests=timeline(s)
    for code,qq in queries(s).items():
        ev[code],answers=record(r,code,out,qq)
        if code=='3' and k!='warm':
            assert ev[code]['fp']==d['history'][n]['eval']['v34']['fp']
            result['v34_diff']=disagreement('v34',answers)
        if code.isdecimal():
            table=report(tests[int(code)],answers,keys)
            print('edition',code,short(table),round(now()-t0,2),flush=True)
            ev[code]['scores']=table
    assert not r.counts['steps']and not r.counts['train']
    result.update(counts=r.counts,seconds=now()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',result)
    print(out.name,result['key_diff'],result.get('v34_diff'),r.counts,flush=True)
