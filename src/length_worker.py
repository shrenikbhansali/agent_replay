"""Paired 32 x 512 forward passes. Reuse the original model-loading and scoring functions."""
import argparse,os,platform
import numpy as np
import torch,transformers
import xn, xn_worker
import length_stage as stage
from lmcore import seed_all,make_run,now


class Matched(xn_worker.Engine):
    def __init__(self,sid,cfg):
        self.cfg=cfg
        self.size,self.task=xn.STREAMS[sid]
        self.z=xn.restore(stage.path(self.task),cfg['inputs'][str(self.task)]['file'])
        self.loaded=None
        self.history=[]


def run(args):
    t0=now()
    cfg=stage.config()
    assert stage.digest(stage.LAUNCH)==args.launch
    sid=args.sid
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert xn.gpu(sid) in torch.cuda.get_device_name().lower()
    seed_all(stage.SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    files=[stage.ROOT/'src'/f for f in stage.CODE if f!='lmcore.py']+[stage.PLAN]
    dest=make_run(stage.name(sid),args,files)
    # Process-local dimensions for this sensitivity study only.
    xn_worker.BATCH=stage.BATCH
    xn_worker.WIDTH=stage.WIDTH
    assert xn_worker.WIDTH==512 and xn_worker.BATCH==32
    engine=Matched(sid,cfg)
    n=len(engine.z['lens'])
    ids=np.arange(n,dtype=np.int64)
    check=ids[:64][::-1].copy()
    values={};events=[]
    torch.cuda.reset_peak_memory_stats()
    for slot in range(3):
        engine.use(slot)
        a,row=engine.measure(ids)
        b,control=engine.measure(check)
        row.update(slot=slot,control_seconds=control['seconds'],control_padded=control['padded'],
                   control_tokens=control['tokens'],control_ties=control['ties'])
        events.append(row)
        values[f'x{slot}']=a
        values[f'y{slot}']=b
        values[f'pos{slot}']=check
        print(row)
    sha=stage.save(dest/'scores.npz',**values)
    sig={f:stage.digest(dest/f) for f in ('args.json','hashes.json')}
    sig['scores.npz']=sha
    print(stage.stamp(dest/'done.json',dict(launch=args.launch,sid=sid,events=events,loads=engine.history,
          files=sig,wall=now()-t0,peak=int(torch.cuda.max_memory_allocated()),gpu=torch.cuda.get_device_name(),
          job=os.environ['SLURM_JOB_ID'],version=dict(torch=str(torch.__version__),python=platform.python_version(),
              transformers=transformers.__version__,cuda=torch.version.cuda))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sid',type=int,choices=range(6))
    p.add_argument('launch')
    run(p.parse_args())

