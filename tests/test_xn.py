"""Exercise the exact worker receipt and forecast code without a real model."""
import argparse,os
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from unittest.mock import patch
from xn import *
import xn_worker as w
import xn_method as method
import xn_stage as s

class Fixed:
    def __init__(self,sid,setup):
        self.sid=sid
        self.task=STREAMS[sid][1]
        self.size=STREAMS[sid][0]
        self.data=inputs(self.task)
        self.history=[];self.slot=-1
    def use(self,slot):
        if slot!=self.slot:
            self.history.append(dict(slot=slot,model=names(self.size)[slot],elapsed=0.))
            self.slot=slot
    def measure(self,idx):
        # Generated deterministic letters, no model call.
        z=np.zeros((len(idx),len(LABELS[self.task])),np.float32)
        z[np.arange(len(idx)),(idx*7+self.slot)%z.shape[1]]=1.
        slots=(len(idx)+BATCH-1)//BATCH*BATCH
        return z,dict(n=len(idx),slots=slots,padded=slots*WIDTH,tokens=int(self.data['lens'][idx].sum()),seconds=0,ties=0)

def trial(f,sid,part):
    sig=digest(SETUP)
    a=argparse.Namespace(phase='paid',part=part,sid=sid,signature=sig)
    with patch.object(w,'Engine',Fixed),patch.object(s,'ROOT',f),patch.object(w.torch.cuda,'get_device_name',lambda:gpu(sid)):
        path=f/'runs'/(label(a.phase,sid,part)+'_'+os.environ['SLURM_JOB_ID'])
        path.mkdir(parents=True)
        stamp(path/'args.json',vars(a))
        stamp(path/'hashes.json',{**load(SETUP)['code'],PLAN.name:digest(PLAN)})
        service=w.Service(path,sid,load(SETUP))
        rec=method.masks(sid,part,service.acquire)
        service.close(a,rec,w.now())
        task=STREAMS[sid][1];meta=inputs(task);y=labels(task)
        proof,scores,events,r,marks=s.receive(sid,a.phase,part,meta,y,sig)
        assert r==rec and len(marks)==422 and sum(marks[22:])==rec['samples']
        pts=s.forecasts(sid,part,rec,marks)
        assert len(pts)==424
        assert sum('lo' in p for p in pts)==(424 if part==1 else 0)
        print('OK',sid,part,rec['cost'],rec['waves'],len(events),len(pts))
if __name__=='__main__':
    with TemporaryDirectory() as d:
        (Path(d)/"src").symlink_to(ROOT/"src",target_is_directory=True)
        for i in (0,1):
            for method_id in range(4):trial(Path(d),i,method_id)
