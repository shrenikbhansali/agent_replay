"""Check several independent completed 299 jobs on one CPU allocation. No fitting choices."""
import argparse,sys,traceback,time
from types import SimpleNamespace
from port_grade import evaluate
from pathlib import Path
if __name__=='__main__':
    errors=[]
    for arg in sys.argv[1:]:
        size,area,policy,cost,acquire,seed,tag=arg.split(',')
        q=SimpleNamespace(size=size,area=area,policy=policy,cost=cost,acquire=acquire,tag=tag,seed=int(seed))
        t=time.monotonic()
        try:
            evaluate(q)
            print('grade ok',arg,round(time.monotonic()-t,1),flush=True)
        except Exception:
            errors.append(arg)
            traceback.print_exc()
    if errors:raise RuntimeError(errors)
