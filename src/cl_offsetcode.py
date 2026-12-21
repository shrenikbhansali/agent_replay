"""Sharp query radii for a label bias of arbitrary size. Certificates using potentials and circulations."""
from itertools import combinations,combinations_with_replacement,permutations,product
import numpy as np
from scipy.optimize import nnls,lsq_linear
from cl_address import DESIGN
from cl_delta_report import save,DEST
from collections import Counter
from fractions import Fraction

def distance(A):
    return (A[:,:,None]!=A[:,None,:]).sum(0)

def short_code(q):
    """Enumerate one balanced code meeting the pigeonhole bound, normalizing first column."""
    assert q in (3,4,5,6)
    word=tuple(sorted(i%3 for i in range(q)))
    target=q*5//6
    cand=np.array(sorted(set(permutations(word))),dtype=int)
    good=distance(cand.T)>=target
    for col in combinations(np.flatnonzero(good[0]),3):
        if all(good[i,j]for i,j in combinations(col,2)):
            code=cand[[0,*col]].T
            if all(max(Counter(a).values())==2 for a in code):return code
    raise ValueError(q)
EXPLICIT={
 6:'0012/0102/0120/2001/1020/1200',
 11:'0012/0112/0120/0221/1010/1012/1021/1200/2100/2101/2201',
 12:'0112/0120/0201/0212/1002/1022/1120/1201/2010/2011/2120/2201',
 18:'0012/0112/0120/0201/0212/0221/1012/1020/1021/1102/1200/1220/2011/2012/2100/2101/2120/2201'}
STACK={7:[3,4],8:[4,4],9:[4,5],10:[5,5],13:[4,4,5],14:[4,5,5]}
def block(q):
    assert q>=3
    if q<=5:return short_code(q)
    if q in EXPLICIT:return np.array([list(map(int,w))for w in EXPLICIT[q].split('/')])
    return np.vstack([block(n)for n in STACK.get(q,[12,q-12])])

def potential(A):
    """A consists of row vectors e_x-e_y for x!=y."""
    n,k=A.shape
    if n==0:return np.zeros(k),np.zeros(n)
    W=np.concatenate([A,-A,-np.eye(n)],axis=1)
    goal=np.ones(n)
    try:v,loss=nnls(W,goal,maxiter=3000)
    except (RuntimeError,ValueError,np.linalg.LinAlgError):
        v=lsq_linear(W,goal,bounds=(0,np.inf),method='bvls',tol=1e-13).x
    x=v[:k]-v[k:2*k];r=np.maximum(0.,1.-A@x)
    assert np.linalg.norm(A.T@r)<1e-7
    assert abs(r.sum()-r@r)<1e-7
    assert np.linalg.norm((goal-W@v)-r)<1e-7
    return x,r
def cyclic(A):
    reach=((A==1).astype(int).T@(A==-1).astype(int))>0
    for i in range(len(reach)):reach|=reach[:,i,None]&reach[None,i,:]
    return np.diag(reach).any()

def verify_pair(u,v,k=3,gamma=1.):
    """Recover primal/dual witnesses. Rows with equal letters generate no comparison."""
    E=np.eye(k)
    a=E[u]-E[v]
    idx=u!=v
    x,t=potential(a[idx])
    r=np.zeros(len(u));r[idx]=t
    rho2=float(r@r)
    if idx.any()and np.max(abs(a.sum(0)))==0:
        assert np.allclose(r[idx],1.)and abs(rho2-idx.sum())<1.e-7
    assert rho2<=idx.sum()+1.e-7
    assert (rho2>1.e-7)==cyclic(a[idx])
    # Common transcript and the tightest compatible score maps.
    mid=-gamma*(2.+np.ptp(x))*((E[u]+E[v])==0)
    shift=gamma*x
    z=gamma*.5*r[:,None]*a
    for y,mult in [(u,1),(v,-1)]:
        raw=mid+mult*z
        new=raw+mult*shift
        score=np.sum(E[y]*new,1)
        other=np.where(E[y]==1.,-np.inf,new).max(1)
        assert np.min(score-other)>=gamma-1.e-7
        gap=mult*np.sum(r*np.sum(a*raw,axis=1))
        assert abs(gap-gamma*rho2)<1e-6
        assert abs(((raw-mid)**2).sum()-gamma**2*rho2/2)<1e-6
    return rho2

def histogram(W):
    return '/'.join(''.join(str(i)for i in r)for r in W)

def enumerate_arcs():
    out=[]
    for k,L in ((2,8),(3,7),(4,4)):
        alphabet=[e for e in product(range(k),repeat=2)if e[0]!=e[1]]
        for q in range(1,L+1):
            for keys in combinations_with_replacement(range(len(alphabet)),q):
                A=np.array([alphabet[g]for g in keys])
                u,v=A.T
                score=verify_pair(u,v,k)
                ratio=Fraction(score).limit_denominator(100000)
                assert np.isclose(float(ratio),score)
                out.append(dict(k=k,distinct=q,pairs=histogram(A),rho_squared=str(ratio),cyclic=int(score>1e-7),
                                equal_margins=int(np.array_equal(np.sort(u),np.sort(v)))))
    return out
def check_codes():
    rows=[]
    for q in range(3,61):
        W=block(q)
        assert W.shape==(q,4)
        assert (np.all(np.sort(W,0)==np.sort(W[:,:1],0)))==(q!=6)
        d=distance(W)[np.triu_indices(4,1)]
        assert d.min()==q*5//6,(q,d)
        assert all(max(Counter(line).values())==2 for line in W)
        opt=q*5//6 if q!=6 else 4.5
        if q<=19:
            assert abs(min(verify_pair(W[:,i],W[:,j])for i,j in combinations(range(4),2))-opt)<1e-7
        rows.append(dict(q=q,table=histogram(W),min_dist=d.min(),total=d.sum(),sq=opt,min_radius=float(np.sqrt(opt/2))))
        if q<=9:print('optimal',q,histogram(W),d,flush=True)
    for name in ('code3','code9'):
        W=DESIGN[name];d=distance(W)[np.triu_indices(4,1)];print(name,d)
        assert d.min()==(2 if name=='code3'else 6)
    return rows

def check_adaptive():
    # All ordered pairs of two reported labels. If joint responses coexist, the union of the
    # nonconstant transitions is acyclic and leads to an explicit second score choice.
    for u,v in product(product(range(3),repeat=2),repeat=2):
        reverse=u==v[::-1]and u[0]!=u[1]
        witnesses=[p for p in permutations(range(3))if all(p[x]<=p[y]for x,y in [u,v])]
        assert bool(witnesses)!=reverse
        if reverse:continue
        second=np.array(witnesses[0])*2.
        for x,y in (u,v):
            bias=np.full(3,-10.);bias[x]=1.
            if x!=y:bias[y]=0.
            for score,t in [(bias,x),(second+bias,y)]:
                assert score[t]>=1+np.delete(score,t).max()
    def collides(words):
        return any(x!=y[::-1]or x[0]==x[1]for x,y in combinations(words,2))
    assert all(collides(z)for z in product(product(range(3),repeat=2),repeat=3))
    # Noiseless price for a pair of target actions is two, three for a ternary response.
    # Lower radius for four keys: all pairs of continuations of a shared first action, scale one.
    r=0;I=np.eye(3)
    for x,x1,x2,y1,y2 in product(range(3),repeat=5):
        u=I[[x,x1,x2]]-I[x]
        v=I[[x,y1,y2]]-I[x]
        assert np.all((u[0]==0)&(v[0]==0))
        assert np.linalg.norm((u-v)/2)<=1+1e-8
        r+=1
    return r
if __name__=='__main__':
    c=check_codes()
    t=check_adaptive()
    a=enumerate_arcs()
    path=DEST/'offsetcode'
    save(path/'codes.csv',c);save(path/'arcs.csv',a)
    print('verified',len(c),'codes',t,'adaptive continuations',len(a),'arc sets',sum(v['cyclic']for v in a),'cycles')

