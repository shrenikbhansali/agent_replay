from cl_continue import *
from cl_factor import alternate,plan
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('arm',type=int,choices=range(4))
    a=p.parse_args()
    state=prepared(a,f'factor_{a.ds}_{a.model}_{a.seed}_{a.arm}',[__file__,ROOT/'src/cl_factor.py',ROOT/'notes/130_factor_pre.md'])
    r,out,stats,ev,t=state
    ev['away']=Pack(r,alternate(a.ds,a.seed))
    rows,exposure=plan(a.ds,a.seed,a.arm)
    stats.update(exposure=exposure,arm=a.arm)
    direct(state,rows,2*B)
