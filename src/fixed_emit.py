"""Replay the four evidence contexts with a fixed demonstration archive."""
import argparse
from api_transfer import attach
from api_collect import arguments,generate
from api_data import ROOT,sha
from solver_collect import init
from lmcore import make_run,seed_all,now,meta
from fixed_bank import WRITERS,old,requests,archive,inputs
def run(a):
    seed_all(a.seed)
    t=now();model=a.model
    path,seq=old(model,a.method)
    dst=make_run(f'fixed275_{model}_{a.method}',a,[__file__,ROOT/'notes/275_fixed_pre.md',
        *[ROOT/'src'/f'{k}.py'for k in ('api_transfer','api_collect','fixed_bank','api_data','api_bank','api_lessons',
            'api_prompts','api_plan','solver_collect','solver_student')]])
    tok,base,spec=init(model)
    net=attach(base,path)
    stats=generate(a,tok,base,dst,requests(model))
    stats.update(model=model,method=a.method,archive=archive(model),inputs=inputs(model),
                 adapter=sha(path/'adapter_model.safetensors'),wall=now()-t)
    meta(dst/'done.json',stats)
    print('complete',model,a.method,stats['prompts'],stats['output'],round(stats['wall'],1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('method',choices=WRITERS)
    arguments(p);p.set_defaults(seed=275)
    run(p.parse_args())
