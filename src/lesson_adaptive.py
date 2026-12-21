"""Causal edits of an adaptive policy. The predictor never receives the response of the pivot."""
from itertools import combinations,product
from math import comb
import numpy as np

def condition(declared,responses):
    # This is an information interface, not access to simulation state.
    return tuple((int(i),responses[int(i)])for i in declared)
def triangle(scores,kind='sign'):
    """Input scores may be asymmetric. Produce a balanced skew matrix of changes with |entry|<=1."""
    W=np.asarray(scores,float)
    m=len(W)
    assert W.shape==(m,m)and np.isfinite(W).all()
    A=W-W.T
    if m<=2:return A*0.
    if kind=='center':
        b=A.mean(1)
        C=A-b[:,None]+b[None,:]
        scale=np.max(abs(C))
        return C/scale if scale>1.e-12 else C*0
    assert kind in ('sign','linear')
    # Use each unordered triple once so that exact antisymmetry also holds on numerical ties.
    u,v,w=[np.asarray(x,int)for x in zip(*combinations(range(m),3))]
    z=A[u,v]+A[v,w]+A[w,u]
    if kind=='sign':
        b=np.where(abs(z)>1.e-11,np.sign(z),0.)/(m-2)
    else:b=z/(max(1.,np.max(abs(z)))*(m-2))
    C=np.zeros_like(W)
    np.add.at(C,(u,v),b);np.add.at(C,(v,w),b);np.add.at(C,(w,u),b)
    G=C-C.T
    assert np.max(abs(G))<=1+1.e-12 and np.max(abs(G.sum(1)))<1.e-11
    return G

def mutate(n,log,predict,rho=.9,kind='sign'):
    """Compute one row from the actual unordered log. Score outputs follow the sorted menu."""
    assert 0<=abs(rho)<=1 and all(0<=a<n for a in log)
    seen=sorted(log);k=len(seen)
    free=sorted(set(range(n))-set(seen))
    assert free
    delta=np.zeros(n)
    if 0<k<n-1:
        for i in seen:
            common=condition([j for j in seen if j!=i],log)
            menu=sorted([i]+free)
            scores=predict(common,tuple(menu))
            G=triangle(scores,kind)
            delta[menu]+=G[menu.index(i)]
        delta/=k
    p=np.zeros(n)
    p[free]=(1.+rho*delta[free])/(n-k)
    assert abs(p.sum()-1)<1.e-10 and p.min()>-1.e-11
    return np.maximum(0.,p)

def all_rows(y,predict,rho=.9,kind='sign'):
    n=len(y)
    f=np.zeros((1<<n,n))
    for s in range((1<<n)-1):
        log={j:v for j,v in enumerate(y)if (s>>j)&1}
        f[s]=mutate(n,log,predict,rho,kind)/comb(n,len(log))
    return f

def dimension(alph,k):
    n=len(alph)
    assert 0<=k<n
    total=0
    for r in range(k+1):
        m,l=n-r,k-r
        c=(m-l)*comb(m,l)-comb(m,l)-comb(m,l+1)+1
        total+=c*sum(int(np.prod([alph[j]-1 for j in indices]))for indices in combinations(range(n),r))
    return total

def constraint_test(alph,k):
    """All row and column equalities and, independently, all six-edge conditional edits."""
    n=len(alph)
    def obs(s):
        for vals in product(*(range(alph[i])for i in s)):
            yield tuple(zip(s,vals))
    def nodes(level):
        return [x for t in combinations(range(n),level)for x in obs(t)]
    row,col=nodes(k),nodes(k+1)
    nbs=lambda r:tuple(sorted(set(range(n))-set(j for j,_ in r)))
    edges=[(s,a)for s in row for a in nbs(s)]
    idx={x:i for i,x in enumerate(edges)}
    B=np.zeros((len(row)+len(col),len(edges)))
    for u,s in enumerate(row):
        for a in nbs(s):B[u,idx[s,a]]=1
    for v,s in enumerate(col,len(row)):
        for a,y in s:
            core=tuple(x for x in s if x[0]!=a)
            B[v,idx[core,a]]=1
    if k>0:
        patches=[(d,t)for d in nodes(k-1)for t in combinations(nbs(d),3)]
    else:patches=[]
    P=np.zeros((len(edges),len(patches)))
    for j,(core,t)in enumerate(patches):
        for i,a in enumerate(t):
            for val in range(alph[a]):
                r=tuple(sorted((*core,(a,val))))
                P[idx[r,t[(i+1)%3]],j]=1
                P[idx[r,t[(i-1)%3]],j]=-1
    assert not np.any(B@P)
    rank=int(np.linalg.matrix_rank(P,tol=1.e-7))if patches else 0
    null=len(edges)-int(np.linalg.matrix_rank(B,tol=1.e-7))
    assert rank==null==dimension(alph,k),(alph,k,rank,null,dimension(alph,k))
    cost=np.vstack((B,np.asarray([a+1 for _,a in edges])[None,:]*B[:len(row)]))
    loss=len(edges)-int(np.linalg.matrix_rank(cost,tol=1.e-7))
    if k==1:assert loss==comb(max(0,n-2),2)
    return dict(reply_sizes=alph,layer=k,edges=len(edges),constraints=len(B),edits=len(patches),
                rank=rank,nullity=null,cost_nullity=loss)

