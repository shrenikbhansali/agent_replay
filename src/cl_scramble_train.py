from cl_continue import *
import cl_scramble as cs
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=['clinc']);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('arm',type=int,choices=range(4))
    a=p.parse_args()
    state=prepared(a,f'scramble_{a.ds}_{a.model}_{a.seed}_{a.arm}',[__file__,ROOT/'src/cl_scramble.py',ROOT/'src/cl_service.py',ROOT/'notes/138_scramble_pre.md'])
    r,out,stats,ev,t=state
    ev.update({k:Pack(r,v)for k,v in cs.variants(a.ds,a.seed).items()})
    rows,settings=cs.histories(a.ds,a.seed,a.arm,cs.base(a.ds,a.seed))
    stats.update(**settings,regrouped=cs.regroup(a.ds,a.seed))
    direct(state,rows,2*B,checkpoints=(N,))
