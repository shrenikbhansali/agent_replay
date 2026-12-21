"""364. Logical tests shared by a family of agents. No hidden answer or grade access.
Each equality matrix has two rows (ordered, multiset), K proposed actions and the
single old answer as last column. -1 is reserved for an unexecutable statement.
"""
from types import SimpleNamespace as NS
from itertools import permutations,product
import numpy as np
def possibilities(g,y):
    g=np.asarray(g,int);n,t,k1=g.shape;k=k1-1
    y=np.asarray(y,int).reshape(n)
    assert t==2 and k>0 and ((y==0)|(y==1)).all()
    assert ((g[:,0]<0)==(g[:,1]<0)).all()
    valid=g>=0
    linked=(g[:,:,:,None]==g[:,:,None,:])&valid[:,:,:,None]
    # Equality in sequence implies equality as bags.
    assert not (linked[:,0]&~linked[:,1]).any()
    # Use each existing denotation as a possible reference, plus a failure for all.
    # Duplicate candidates add no new possible label pattern.
    labels=np.concatenate([linked.reshape(n,-1,k1),np.zeros((n,1,k1),bool)],axis=1)
    ok=labels[:,:,-1]==y[:,None]
    assert np.all(ok.any(1))
    h=labels[:,:,:k];outcomes=h.astype(np.int8)
    lower=np.all(h|~ok[:,:,None],axis=1)
    upper=np.any(h&ok[:,:,None],axis=1)
    # Test membership after projection. Older answers may coincide in one order sense only.
    basis=np.left_shift(1,np.arange(k))
    codes=h@basis
    supported=np.any((codes[:,:,None]==codes[:,None,:])&ok[:,None,:],axis=2)
    allow=supported[:,:-1].reshape(n,2,k1)[:,:,:k]
    null=supported[:,-1]
    possible=allow&(g[:,:,:k]>=0)
    assert np.all(null|np.any(possible,(1,2)))
    # worst-case advantage of i over j, using a common hidden truth
    upperdiff=np.max(np.where(ok[:,:,None,None],outcomes[:,:,:,None]-outcomes[:,:,None,:],-2),axis=1)
    assert np.all(np.diagonal(upperdiff,axis1=1,axis2=2)==0)
    assert np.all(upperdiff+upperdiff.swapaxes(1,2)>=0)
    return NS(valid=valid[:,0,:k],eq=linked[:,:,:k,:k],y=y,h=outcomes,ok=ok,code=codes,
        allow=allow,null=null,lo=lower.astype(int),hi=upper.astype(int),diff=upperdiff)
def rate(indices,t):
    i=np.arange(len(indices))
    return t.lo[i,indices],t.hi[i,indices]
def gap(a,b,t):
    """Sharp bounds on reward(a)-reward(b), sample by sample."""
    i=np.arange(len(a));assert len(a)==len(b)
    return -t.diff[i,b,a],t.diff[i,a,b]
def rule(valid,eq,order,mode):
    order=np.array(order,int)
    valid=valid[:,order]
    if mode=='single':return np.full(len(valid),order[0])
    counts=eq[:,0].sum(-1)[:,order]if mode=='vote'else valid.astype(int)
    return order[np.argmax(counts,axis=1)]
def menu(valid,eq,one=False):
    k=valid.shape[1]
    if one:
        return {f'single{i}':rule(valid,eq,[i],'single')for i in range(k)}
    return {mode+''.join(map(str,p)):rule(valid,eq,p,mode)for p in permutations(range(k))for mode in ('first','vote')}
def select(family,test):
    """Deterministic finite-rule minimax regret and maximin. Sharp, no sampling independence assumed."""
    names=list(family)
    m=len(names);n=len(test.lo)
    plans=np.column_stack([family[k][:n]for k in names])
    ix=np.arange(n)[:,None]
    lower=test.lo[ix,plans].sum(axis=0)
    upper=test.hi[ix,plans].sum(axis=0)
    # gaps[left,right] is max_{compatible truths} (#wins on left - #wins on right)
    gaps=np.column_stack([test.diff[ix,plans,plans[:,[j]]].sum(0)for j in range(m)])
    assert gaps.shape==(m,m) and np.all(np.diag(gaps)==0)
    regret=gaps.max(axis=0)
    assert np.all(regret>=0)
    robust=min(range(m),key=lambda j:(regret[j],-lower[j],j))
    strict=min(range(m),key=lambda j:(-lower[j],regret[j],j))
    return names[robust],names[strict],dict(names=names,lower=lower.tolist(),upper=upper.tolist(),regret=regret.tolist(),gaps=gaps.tolist())
def simulate():
    # Exhaust every ordered/bag outcome on three candidates plus the old commitment.
    # 0 and 1 are permutations, 2 differs even under bag comparison.
    n=0
    for tup in product([-1,0,1,2],repeat=4):
        g=np.array([tup,[0 if v==1 else v for v in tup]])
        for y in (0,1):
            if tup[-1]<0 and y:continue
            t=possibilities(g[None],np.array([y]))
            worlds=set()
            for order in (0,1):
                for value in [0,1,2,3]:
                    z=tuple(map(int,g[order]==value))
                    if z[-1]==y:worlds.add(z[:-1])
            assert set(map(tuple,t.h[0,t.ok[0]]))==worlds
            assert t.null[0]==((0,0,0)in worlds)
            for order,j in product(range(2),range(3)):
                u=tuple(int(g[order,j]>=0 and v==g[order,j])for v in g[order,:3])
                assert (u in worlds)==t.allow[0,order,j]
            for i,j in product(range(3),repeat=2):
                a,b=gap([i],[j],t)
                z=[x[i]-x[j]for x in worlds]
                assert min(z)==a.item()and max(z)==b.item()
            n+=1
    print('exhausted',n)
    # Exhaust consistent truths jointly and compare every pair of menu rules.
    g=np.array([[[0,1,0,2],[0,0,0,2]],[[1,0,2,0],[1,0,0,0]],[[0,-1,2,0],[0,-1,2,0]]])
    t=possibilities(g,[0,1,0])
    for one in [False,True]:
        f=menu(t.valid,t.eq,one);a,b,ans=select(f,t)
        y=[]
        for z in product(*[h[ok]for h,ok in zip(t.h,t.ok)]):
            y.append([sum(v[k]for v,k in zip(z,plan))for plan in f.values()])
        y=np.array(y)
        assert np.array_equal(y.min(axis=0),ans['lower'])and np.array_equal(y.max(axis=0),ans['upper'])
        assert np.array_equal((y[:,:,None]-y[:,None,:]).max(axis=0),ans['gaps'])
        print('minimax',one,len(f),a,b,len(y))
if __name__=='__main__':simulate()
