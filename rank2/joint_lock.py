"""Can the same GPQA calibration and actual rounded columns hide a material reversal?

Study created after examination of the results. Only private ordinal candidate
solutions and diagnostics go to local scratch. Exact replay required.
"""
from fractions import Fraction as Q
from pathlib import Path
import os,json,sys
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy import sparse
from rank2.joint_extra import read,setup,solve

CASES=dict(dyadic=[4,8,16],small=list(range(3,9)),first12=list(range(3,13)),first16=list(range(3,17)),
           first20=list(range(3,21)),first24=list(range(3,25)))
TARGS={1:-5,12:5}
DELTA=1.e-7

def model(data,ks,target,limit=35):
    edges,eq,values,orig=data
    n,m=eq.shape
    lower=[];upper=[];a=[]
    for k in ks:
        z=orig[k-1];value=round(z*10000)
        lo=float((Q(2*value-1,20000)-z)*n)
        hi=float((Q(2*value+1,20000)-z)*n)
        # Keep a strict margin to absorb numerical tolerance.
        lower.append(100*(lo+DELTA))
        upper.append(100*(hi-DELTA))
        a.append(values[:,k-1]*100)
    A=sparse.vstack([eq,np.array(a),values[:,[-1]].T],format='csc')
    z=milp(np.ones(m),integrality=np.ones(m),bounds=Bounds(0.,1.),
        constraints=LinearConstraint(A,np.r_[np.zeros(n),lower,target],np.r_[np.ones(n),upper,target]),
        options={'time_limit':limit,'mip_rel_gap':.01,'presolve':True})
    out=dict(status=z.status,feasible=z.x is not None)
    if out['feasible']:
        ids=np.flatnonzero(z.x>.5)
        assert np.max(abs(z.x-z.x.round()))<1.e-5
        action=np.array([edges[v] for v in ids])
        assert len(np.unique(action))==2*len(ids)
        assert sum(values[ids,-1])==target
        unrounded=np.array([float(q) for q in orig])+values[ids].sum(0)/n
        assert all(round(unrounded[k-1]*10000)==round(orig[k-1]*10000) for k in ks)
        out.update(count=len(ids),picks=ids.tolist(),objective_bound=z.mip_dual_bound)
    return out

def run(tests):
    y,b,X,allow=read('gpqa')
    path=Path(os.environ['RANK_PRIVATE'])/'lock.json'
    test=tests or list(CASES)
    inputs={a:setup(y,b,allow,X[:,:,a]) for a in TARGS}
    result={}
    for a,u in inputs.items():
        print('LP',a,[round(solve(u,CASES[k],256,np.sign(TARGS[a])),2) for k in test])
    for k in test:
        for a,data in inputs.items():
            cap=solve(data,CASES[k],256,np.sign(TARGS[a]))
            for gap in (5,10):
                if gap>cap+1.e-5:continue
                target=gap*int(np.sign(TARGS[a]))
                item=model(data,CASES[k],target,45 if gap==5 else 15)
                result[f'{k}_{a}_{target}']=item
                print(k,a,target,item['status'],item.get('count'),item.get('objective_bound'))
                path.write_text(json.dumps(result))
    print('PASS joint_lock')
if __name__=='__main__':run(sys.argv[1:])
