"""Re-use the exact study 182 runner with a two-cycle parent."""
import argparse
import cl_reopen_train as model
from cl_reopen import SEEDS,TYPES,ROOT
from cl_alias import HIST
from cl_duration_train import directory
_original_make=model.make_run
def create(name,a,inputs):
    assert a.model in ('olmo1','smol17') and a.arm in TYPES[:3]
    return _original_make('long_'+name,a,[*inputs,__file__,ROOT/'notes/184_reopen_pre.md'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','smol17'])
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('history',type=int,choices=HIST)
    p.add_argument('arm',choices=TYPES[:3])
    model.make_run=create
    model.directory=lambda m,s,h,k:directory(m,s,h,2,k)
    model.run(p.parse_args())
