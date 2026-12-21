"""Check layer moments of stopped histories against direct service and coordinate constraints."""
from itertools import combinations,product
from collections import Counter
from math import comb
import numpy as np,json,sys,time
from pathlib import Path
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,coo_matrix,vstack,hstack
from lesson_flow import layer,flat,topology,order_flow,margins
from lesson_twin import graph,verify,terminal

DEST=Path(__file__).resolve().parents[1]/'results'/'skills'
def tests(n,k,r,s):
    u,a,v,rows,cols,i,j=layer(n,k)
    piv=1<<a
    mask,bit,memb,d=topology(n)[:4]
    C0=np.r_[(u==rows[:,None]),(v==cols[:,None])]
    z0=np.linalg.svd(C0.astype(float),full_matrices=True)[-1][len(rows)+len(cols)-1:].T
    assert np.max(abs(C0@z0),initial=0.)<1e-10
    dim=z0.shape[1]
    if dim==0:return (0,0)
    # Direct constraints for first success in each A and observation of each B.
    A=mask[(0<d)&(d<=s)]
    B=mask[d<=r]
    hits=((A[:,None]&u)==0)&((A[:,None]&v)!=0)
    count=(B[:,None]&v)==B[:,None]
    whole=(hits[:,None,:]&count[None,:,:]).reshape(-1,len(u))
    C=mask[d<=r+s-1]
    pred=((C[:,None]&u)==C[:,None])[:,None,:]&(piv==bit[:,None])[None,:,:]
    direct=z0.T@((whole.T.astype(float)@whole)@z0)
    derived=z0.T@(pred.reshape(-1,len(u)).T.astype(float)@(pred.reshape(-1,len(u))@z0))
    def ranks(x):return int(np.linalg.matrix_rank(x,tol=1.e-8))
    assert ranks(direct)==ranks(derived)==ranks(direct+derived)
    free=dim-ranks(derived)
    h=s+r-1
    assert bool(free)==(h<k<n-h-1)
    return int(dim),int(free)

def checker(n,r):
    m=n-2*r;assert m>=3
    orders=[[],[]]
    fixed=2*r
    def useful(mask):
        pairs=[((mask>>(2*i))&3)for i in range(r)]
        if 0 in pairs:return False
        if 3 in pairs:return bool(mask&((1<<(n-1))|(1<<(fixed+1))))
        need=n-1 if pairs.count(2)%2==0 else fixed+1
        return bool(mask&(1<<need))
    for b in product(range(2),repeat=r):
        left=[2*i+v for i,v in enumerate(b)]
        right=[2*i+1-v for i,v in enumerate(b)]
        for start in range(m):
            for t in range(2):
                direction=(-1)**(sum(b)+t)
                cycle=[fixed+(start+direction*j)%m for j in range(m)]
                orders[t].append(left+cycle+right)
    f,g=map(order_flow,orders)
    verify(f,g)
    mask,bit,memb,d,u,a,v=topology(n)
    def distribution(z,h):
        s,t,_,probs=terminal(z,1<<h)
        return np.bincount(s|(1<<t),weights=probs,minlength=1<<n)
    for h in range(n):
        delta=distribution(f,h)-distribution(g,h)
        for k in range(1,n+1):
            use=np.where((d==k)&(abs(delta)>1.e-14))[0]
            if not len(use):continue
            subset=mask[d<=r,None]
            change=delta[use]@((use&subset)==subset).T
            assert np.max(abs(change))<1.e-9
            if h!=fixed:continue
        if h==fixed:
            payoff=np.array([useful(p)for p in mask])
            gap=float(delta@payoff)
            assert abs(gap-(m-2.)/m)<1e-9
            # Information test for a single distinguished opening hit.
            pos=sum(1 for t in delta if t>1.e-9)
            assert pos>0
    return dict(n=n,r=r,orders=len(orders[0]),gap=gap)

def sharp(n,criterion='free'):
    # n tools, single success at zero. Two additional items needed by the next task.
    mask,bit,memb,k,u,a,v=topology(n)
    m=len(u)
    A,b,row,col=graph(n)
    moment=[]
    for t in range(1,n):
        for h in range(n):
            idx=(a==h)&(k[u]==t)
            for j in range(n):
                if j==h:continue
                take=np.where(idx&memb[u,j])[0]
                if len(take):moment.append(take)
    C=csr_matrix((np.ones(sum(map(len,moment))),np.concatenate(moment),
                    np.cumsum([0]+list(map(len,moment)))),shape=(len(moment),m))
    A=vstack([A,hstack([C,-C])])
    b=np.r_[b,np.zeros(C.shape[0])]
    if criterion=='uniform':
        R=row
    elif criterion=='ranks':
        R=coo_matrix((np.ones(m),(n*k[u]+a,np.arange(m))),shape=(n*n,m))
    elif criterion=='free':R=None
    else:raise ValueError(criterion)
    if R is not None:
        A=vstack([A,hstack([R,csr_matrix(R.shape)])])
        b=np.r_[b,R@flat(n)[u,a]]
    c=((a==0)&memb[u,1]&memb[u,2]).astype(float)
    sol=linprog(np.r_[-c,c],A_eq=A,b_eq=b,method='highs',options=dict(primal_feasibility_tolerance=1.e-8,
          dual_feasibility_tolerance=1.e-8))
    assert sol.success,sol.message
    fs=[]
    for w in np.split(sol.x,2):
        f=np.zeros_like(flat(n))
        f[u,a]=np.maximum(w,0.)
        fs.append(f)
    verify(*fs)
    gap=-float(sol.fun)
    assert np.max(abs(C@(fs[0]-fs[1])[u,a]))<1.e-7
    if criterion=='free':assert gap+.000001>=.5*(n-4)/(n-2)
    else:assert gap<=.5*(n-4)/n+.000001
    return dict(n=n,criterion=criterion,gap=gap,free_guess=.5*(n-4)/(n-2),rank_upper=.5*(n-4)/n)
def run():
    start=time.monotonic()
    rows=[]
    for n in range(3,8):
        for k in range(1,n-1):
            for r in range(1,min(n,4)):
                for s in range(1,min(n,4)):
                    base,rem=tests(n,k,r,s)
                    rows.append(dict(n=n,k=k,r=r,s=s,base=base,remaining=rem))
        print(n,'direct tests',len(rows),'time',round(time.monotonic()-start,2))
    gaps=[checker(n,r)for n in range(5,11)for r in range(1,(n-3)//2+1)]
    result=dict(direct=rows,construction=gaps)
    (DEST/'degree_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print('verified',len(rows),len(gaps))
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        vals=[]
        for n in range(5,int(sys.argv[1])+1):
            for tag in ('uniform','ranks','free'):
                t=time.monotonic()
                row=sharp(n,tag)
                vals.append(row)
                print(row,round(time.monotonic()-t,2),flush=True)
            (DEST/'degree_lp.json').write_text(json.dumps(vals,indent=2)+'\n')
