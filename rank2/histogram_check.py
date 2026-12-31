"""Independent LP endpoint check of histogram.json. Run as a CPU job."""
from pathlib import Path
import json,os,sys,hashlib
from math import comb
from fractions import Fraction as Q
from scipy.optimize import linprog
import numpy as np

def check(source):
    path=Path(source)
    z=json.loads(path.read_text())
    data=Path(__file__).resolve().parent/'evidence/census'
    cnt,records,err=0,0,0.
    assert len(z['panels'])==16
    for key,panel in z['panels'].items():
        raw=(data/(key+'.json')).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==panel['digest']
        a=json.loads(raw)
        t=a['t']; counts=np.array(a['class_counts'])
        mx=[sum(min(i+1,j)*n for j,n in enumerate(counts))/sum(counts) for i in range(t)]
        assert len(panel['rows'])==len(a['models'])
        W=np.array([[comb(t-i-1,k-1)/comb(t,k) for i in range(t)] for k in range(1,t+1)])
        A=np.vstack((np.diff(np.eye(t),axis=0),np.tril(np.ones((t,t)))[:-1]))
        b=np.r_[np.zeros(t-1),mx[:-1]]
        for j,r in enumerate(panel['rows']):
            assert j==r['a'] and r['model']==a['models'][j]
            records+=1
            y=a['utility'][j]
            kw=dict(A_ub=A,b_ub=b,A_eq=W[:2],b_eq=y[:2],bounds=(0,1),method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            if not r['feasible']:
                assert linprog(W[0],**kw).status==2
                continue
            for word,sign in [('lo',1),('hi',-1)]:
                u=np.array(list(map(float,map(Q,r[word]))))
                for v in W[2:]:
                    result=linprog(sign*v,**kw)
                    assert result.success,result.message
                    err=max(err,abs(result.fun-sign*(u@v)))
                    assert err<1e-7, (key,j,err)
                    cnt+=1
    assert records==120
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    proof=dict(job=os.environ['SLURM_JOB_ID'],source=digest(path),panels=len(z['panels']),models=records,
        endpoints=cnt,max_error=err,program=digest(__file__))
    print(proof)
    (Path(os.environ['RANK_PRIVATE'])/'histogram_check.json').write_text(json.dumps(proof,indent=2)+'\n')
if __name__=='__main__':check(sys.argv[1])
