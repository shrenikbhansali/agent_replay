"""Paired branches from six 123 endpoints. All frozen hashes checked by worker."""
from cl_launch import *
import glob
from cl_delta import SEEDS,DSETS
p=argparse.ArgumentParser()
p.add_argument('tag');p.add_argument('model')
p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
p.add_argument('--ds',nargs='+',default=DSETS)
p.add_argument('--arms',nargs='+',default=['other.0','empty.0','other.2','empty.2','mixed.0','mixed.2'])
p.add_argument('--slots',nargs='+');p.add_argument('--minutes',type=int,default=12)
p.add_argument('--exclude',nargs='*',default=[])
a=p.parse_args()
jobs=[]
for arm in a.arms:
    z,replay=arm.split('.')
    assert z in ('other','mixed','empty','confirm')
    for seed in a.seeds:
        for ds in a.ds:
            s=f'{ds}_{a.model}_{seed}'
            prev=[k.parent.name for k in ROOT.glob(f'runs/delta_{s}_warm_0_*/complete.json')]
            assert len(prev)==1,(s,prev)
            assert not list(ROOT.glob(f'runs/delta_{s}_{z}_{replay}_*/complete.json'))
            gpu='h200'if ds=='clinc' else 'h100'
            suffix=f'--parent {prev[0]} --replay {replay}'
            jobs.append((f'dl{ds[0]}{seed}'+z[0]+replay,gpu,a.minutes,f'src/cl_delta_train.py {ds} {a.model} {seed} {z} '+suffix))
submit(a.tag,jobs,a.slots,a.exclude)

