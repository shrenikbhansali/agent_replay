"""A checkable lower bound on the number of budgets any table must use.
Search heuristics propose matrices. Only rational certificates are used.
"""
from fractions import Fraction as Q
from pathlib import Path
from functools import lru_cache
import os,json,sys
from rank2.short_table import weights

def exact_bound(t,I,Z):
    """Verify a nearly right-inverse A, exact zero sum columns.
    If ||W_I A - Id||_inf <= eta < 1 then m=|I|-1 arbitrary noiseless
    linear measurements have worst-case error >= (1-eta)/(2||A||_inf).
    """
    r=len(I)
    assert t%2==0 and 1<r<t and len(set(I))==r and min(I)>=2 and max(I)<=t
    assert len(Z)==t and {len(row) for row in Z}=={r}
    assert all(sum(col)==0 for col in zip(*Z))
    M=max(sum(map(abs,row)) for row in Z)
    eta=max(sum(abs(sum(x*y for x,y in zip(weights(t,k),col))-int(i==j))
      for j,col in enumerate(zip(*Z))) for i,k in enumerate(I))
    assert 0<=eta<1 and M>0
    return (1-eta)/(2*M),M,eta

def verify(path):
    record=json.loads(Path(path).read_text())
    for result in record['bounds']:
        Z=[[Q(v) for v in row] for row in result['matrix']]
        y,M,eta=exact_bound(record['t'],result['I'],Z)
        assert list(map(str,(y,M,eta)))==[result[k] for k in ['lower','norm','residual']]
        assert result['m']==len(result['I'])-1 and float(y)==result['error']
    return record

def primal(t,W,I):
    import numpy as np
    import scipy.sparse as sp
    from scipy.optimize import linprog
    r=len(I); q=t*r
    # A_ij = positive_ij-negative_ij, row-major
    F=sp.kron(W[[0]+[k-1 for k in I]],sp.eye(r))
    y=np.vstack((np.zeros(r),np.eye(r))).ravel()
    # All row norms bounded by one additional unknown
    G=sp.kron(sp.eye(t),np.ones((1,r)))
    c=np.r_[np.zeros(2*q),1]
    res=linprog(c,A_ub=sp.hstack([G,G,-np.ones((t,1))]),b_ub=np.zeros(t),
        A_eq=sp.hstack([F,-F,sp.csr_matrix((len(y),1))]),b_eq=y,
        method='highs-ds',options={'time_limit':70,'dual_feasibility_tolerance':1e-9,
                                  'primal_feasibility_tolerance':1e-9})
    if not res.success:
        print(res.message,flush=True)
        return None
    Z=(res.x[:q]-res.x[q:2*q]).reshape(t,r)
    Z=[[Q(f'{v:.12f}') for v in row] for row in Z[:-1]]
    Z.append([-sum(col) for col in zip(*Z)])
    lower,M,eta=exact_bound(t,I,Z)
    return dict(I=list(map(int,I)),matrix=[[str(v) for v in row] for row in Z],m=r-1,
        norm=str(M),residual=str(eta),error=float(lower),lower=str(lower))

def optimize(t,r):
    """Search for small inverse norm. Alternating RHS relaxation accelerates node selection."""
    import numpy as np
    from scipy.optimize import linprog
    W=np.array([weights(t,k) for k in range(1,t+1)],float)
    y=np.r_[0,(-1.)**np.arange(r)]
    @lru_cache(None)
    def alternation(I):
        sub=W[[0]+[k-1 for k in I]]
        z=linprog(np.r_[np.zeros(t),-1],A_eq=np.column_stack([sub,-y]),b_eq=np.zeros(r+1),
            bounds=[(-.5,.5)]*t+[(0,None)],method='highs-ds')
        return -z.fun if z.success else -np.inf
    def improve(seq):
        for pass_no in range(12):
            old=tuple(seq)
            for i in range(r):
                a=seq[i-1]+1 if i else 2
                b=seq[i+1]-1 if i<r-1 else t
                def rank(k):return alternation(tuple(seq[:i]+[k]+seq[i+1:]))
                seq[i]=max(range(a,b+1),key=rank)
            if tuple(seq)==old:break
        return tuple(seq)
    nodes=set()
    for beta in [1.,1.6,2.5]:
        seq=np.rint(2+np.arange(r)+(t-r-1)*np.linspace(0,1,r)**beta).astype(int)
        nodes.add(improve(seq.tolist()))
    I=max(nodes,key=alternation)
    print('opt',t,r,alternation(I),I,alternation.cache_info(),flush=True)
    ret=primal(t,W,I)
    if ret:print('cert',ret['m'],ret['error'],flush=True)
    return ret

def main(t,rs):
    out=Path(os.environ['RANK_PRIVATE'])/f'width_{t}.json'
    result=dict(t=t,bounds=[],job=os.environ['SLURM_JOB_ID'])
    for r in rs:
        cert=optimize(t,r)
        if cert:result['bounds'].append(cert)
        out.write_text(json.dumps(result,indent=2)+'\n')
        assert result==verify(out)

if __name__=='__main__':
    if sys.argv[1].endswith('.json'):
        for p in sys.argv[1:]:verify(p)
    else:main(int(sys.argv[1]),list(map(int,sys.argv[2:])))
