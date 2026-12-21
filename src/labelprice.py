"""367. Worst-case optimal exact evaluation using old answers, including order ambiguity.
The policy never reads the unknown target. A callback implements a single binary test.
"""
import sys,math,itertools,collections,random,numpy as np
from functools import lru_cache
def inspect(eq,C,old,test):
    """Ordered and bag equality codes have an extra column for an old answer. old is None, 1 or 0."""
    k=C.shape[1]
    assert len(eq[0])==len(eq[1])==k+1 and len(eq)==2 and C.ndim==2
    groups=collections.defaultdict(list);bag={};active=0
    for j,(x,b)in enumerate(zip(*eq)):
        if x<0:assert b<0;continue
        assert b>=0 and b==bag.setdefault(x,b)
        if j<k and C[:,j].any():
            groups[x].append(j);active+=1
    rows={x:C[:,v].sum(1)for x,v in groups.items()}
    nz={x:v for x,v in rows.items()if v.any()}
    zero=C[:,0]*0
    priority=sorted(nz,key=lambda x:(-len(groups[x]),min(groups[x])))
    first=eq[0][-1];coarse=eq[1][-1]
    raw=int(np.count_nonzero(C.any(0)))
    info=dict(raw=raw,valid=active,ordered=len(rows),nonzero=len(nz))
    def query(x):return test(groups[x][0])
    def economic(b,ignore=None):return [x for x in priority if bag[x]==b and x!=ignore]
    # Old pass fixes the only possible two answers. A sibling distinguishes them if needed.
    if old==1:
        assert first>=0
        u=nz.get(first,zero)
        kin=economic(coarse,first)
        other=sum((nz[x]for x in kin),zero)
        bound=int(bool(other.any()))
        return (u+other if bound and query(kin[0])else u),dict(**info,bound=bound)
    closed=set()
    if old==0:
        if first in priority:priority.remove(first)
        closed.add(coarse)
    info.update(bound=len(priority))
    for x in priority:
        b=bag[x]
        if not query(x):closed.add(b);continue
        if b in closed:return nz[x],info
        kin=economic(b,x)
        other=sum((nz[y]for y in kin),zero)
        if other.any()and query(kin[0]):return nz[x]+other,info
        return nz[x],info
    return zero,info
def colors(groups):
    """Possible reward vectors for active programs including the optional old action."""
    n=len(groups[0])
    return sorted({(0,)*n}|{tuple(int(c==z)for c in g)for g in groups for z in g if z>=0})
def tree(worlds,outcomes,prob=None):
    """Exhaustive decision tree search, independent of the certificate."""
    k=len(worlds[0])
    @lru_cache(None)
    def dp(ids):
        if len({outcomes[j]for j in ids})<=1:return 0.
        best=math.inf
        for a in range(k):
            cells=[tuple(j for j in ids if worlds[j][a]==bit)for bit in [0,1]]
            if any(not z for z in cells):continue
            # Unnormalized probability times expected number of tests below the node.
            if prob is None:v=1.+max(dp(z)for z in cells)
            else:v=sum(prob[j]for j in ids)+sum(dp(z)for z in cells)
            best=min(best,v)
        return best
    return dp(tuple(range(len(worlds))))
def bayes(buckets,q0,q,Q):
    """Singleton probabilities q, bag probabilities Q. Disjoint sets, all valid classes distinct."""
    assert all(len(z)>1 for z in buckets.values())
    h={k:max(v,key=lambda j:(q[j],-j))for k,v in buckets.items()}
    k=len(q);marginal=list(q)
    for b,j in h.items():marginal[j]+=Q[b]
    order=sorted(range(k),key=lambda j:(-marginal[j],j));pos=[order.index(j)+1 for j in range(k)]
    loss=k*q0+sum(pos[j]*p for j,p in enumerate(q))+sum(pos[h[b]]*Q[b]+Q[b]+q[h[b]]for b in buckets)
    return loss,order
def test():
    rng=np.random.default_rng(367);nt=nc=ne=0;forced=0
    for raw in itertools.product([-1,0,1,2],repeat=5):
        g=np.array([raw,[z//2 for z in raw]])
        H=colors(g)
        for old in [None,0,1]:
            possible=sorted({tuple(s[:-1])for s in H if old is None or s[-1]==old})
            if not possible:continue
            for C in (np.eye(4,dtype=int),np.array([[1,-1,-1,1]]),np.array([[1,-1,0,0]]),rng.integers(-1,2,(2,4))):
                wanted=[tuple(C@h)for h in possible]
                expected=tree(possible,wanted)
                horizon=0
                for h,z in zip(possible,wanted):
                    asks=[]
                    def query(j):
                        assert j not in asks
                        asks.append(j);return h[j]
                    v,a=inspect(g,C,old,query)
                    assert tuple(v)==z and a['bound']==expected and len(asks)<=expected
                    horizon=max(horizon,len(asks))
                    nc+=1
                assert expected==horizon
                forced+=int(expected==0);nt+=1
    for k in range(2,9):
        for _ in range(80):
            ids=rng.integers(0,k//2+1,size=k)
            sets={int(b):np.where(ids==b)[0].tolist()for b in set(ids)if sum(ids==b)>1}
            p=rng.random(k+len(sets)+1);p/=p.sum()
            none=p[0];one=p[1:k+1];pack=dict(zip(sets,p[k+1:]))
            perm=[tuple([0]*k)]+list(map(tuple,np.eye(k,dtype=int)))+[tuple(map(int,ids==b))for b in sets]
            cost,order=bayes(sets,none,one,pack)
            assert abs(cost-tree(perm,perm,p))<1.e-10
            prior=np.array(perm).T@p
            assert abs(prior[order[0]]-prior.max())<1.e-10
            ne+=1
    print('verified',nt,'contexts',nc,'branches',forced,'free',ne,'expectations')
if __name__=='__main__':test()
