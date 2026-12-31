"""Locate the sharp boundary for hiding a perfect-vs-zero endpoint at 2 decimals."""
from rank2.rotation_risk import Q,fit,box,verify
from pathlib import Path
import json,os,sys
def run(t,start,end):
    p=Path(os.environ['RANK_PRIVATE'])/f'horizon_{t}.json'
    reports={}
    for b in range(start,end+1):
        eps={k:Q(1,20000) for k in range(1,b+1)}
        eps[1]=Q(0)
        a=box(t,t,eps)
        eps[2]=Q(0)
        z=fit(t,t,eps)
        print(t,b,a['lo'],a['hi'],z['lo'],z['hi'],flush=True)
        reports[str(b)]=dict(box=a,files=z)
        p.write_text(json.dumps(dict(t=t,job=os.environ['SLURM_JOB_ID'],reports=reports),indent=2)+'\n')
        verify(p)
if __name__=='__main__':
    if sys.argv[1]=='default':
        run(64,17,22)
        run(32,8,12)
    else:run(*map(int,sys.argv[1:]))
