from cl_continue import *
from cl_sparse import assign,DOSES
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('dose',type=int,choices=DOSES)
    a=p.parse_args()
    state=prepared(a,f'sparse_{a.ds}_{a.model}_{a.seed}_{a.dose}',[__file__,ROOT/'src/cl_sparse.py',ROOT/'notes/135_sparse_pre.md'])
    rows,info=assign(a.ds,a.seed,a.dose)
    state[2].update(**info)
    direct(state,rows,2*B)
