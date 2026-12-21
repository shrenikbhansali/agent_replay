from cl_continue import *
from cl_calendar import make,BACKS,SCHEDULES,P
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('back',choices=BACKS);p.add_argument('sched',type=int,choices=SCHEDULES)
    a=p.parse_args()
    files=[__file__,ROOT/'src/cl_calendar.py',ROOT/'src/cl_service.py',ROOT/'notes/137_calendar_pre.md']
    state=prepared(a,f'calendar_{a.ds}_{a.model}_{a.seed}_{a.back}_{a.sched}',files)
    rows,info=make(a.ds,a.seed,a.back,a.sched)
    state[2].update(**info)
    direct(state,rows,2*B,checkpoints=tuple(k*P for k in range(1,5)))
