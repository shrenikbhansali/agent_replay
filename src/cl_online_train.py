"""One original step plus two memories drawn before observing that step."""
from cl_continue import *
from cl_online import ARMS,BLOCKED,EXTRA,assemble
from cl_calendar import P
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('sched',type=int,choices=BLOCKED);p.add_argument('method',choices=ARMS)
    a=p.parse_args()
    files=[__file__]+[ROOT/q for q in ('src/cl_online.py','src/cl_calendar.py','src/cl_service.py','src/cl_catalog.py',
           'src/cl_anchor.py','src/cl_transport.py','notes/148_online_pre.md','notes/148_online_audit.md')]
    state=prepared(a,f'online_{a.ds}_{a.model}_{a.seed}_{a.sched}_{a.method}',files)
    rows,info=assemble(a.ds,a.seed,a.sched,a.method)
    state[2].update(**info)
    direct(state,rows,2*B+EXTRA,checkpoints=tuple(k*P for k in range(1,5)))
