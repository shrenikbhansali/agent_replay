from cl_continue import *
from cl_service import swapped,histories

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('arm',type=int,choices=range(4))
    a=p.parse_args()
    state=prepared(a,f'service_{a.ds}_{a.model}_{a.seed}_{a.arm}',[__file__,ROOT/'src/cl_service.py',ROOT/'notes/134_service_pre.md'])
    r,out,stats,ev,t=state
    ev['swap']=Pack(r,swapped(a.ds,a.seed))
    rows,settings=histories(a.ds,a.seed,a.arm)
    stats.update(**settings)
    direct(state,rows,2*B)
