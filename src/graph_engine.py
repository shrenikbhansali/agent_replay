"""Executable selection programs for the controlled TaskBench menu. No labels in prediction."""
import itertools,heapq,os,sys
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
import numpy as np
from graph_public import defs,AREACODES,load,paths,queries,sha,read,ROOT,SPLITS
from graph_tasks import OUT
from graph_split import part
from api_bank import completed,verify
AREAS=list(AREACODES.values())
def totals(model,area):
    if model=='olmo1':return 2 if area=='multimedia'else 3
    if model=='olmo7':return 3 if area=='multimedia'else 4
    if model=='olmo13':return 5 if area=='multimedia'else 7
    raise ValueError(model)
def checked(model,area,ix,total):
    alpha=next(k for k,v in AREACODES.items()if v==area)
    d=completed(f'graph276_{model}_{alpha}_{ix}of{total}')
    verify(d,[k+'.py'for k in ('graph_prior','graph_tasks','graph_public','graph_split','skill_prior','solver_data','lmcore')])
    meta=read(d/'done.json');args=read(d/'args.json')
    assert args['part']==ix and args['total']==total and args['area']==alpha and args['model']==model
    assert meta['files']=={p.name:sha(p)for p in paths(area)}
    assert meta['scores']==sha(d/'scores.npy')and meta['counts']['train']==0
    data=load(area)
    keys=list(data)[ix::total]
    assert meta['keys']==[list(k)for k in keys]
    vals=np.load(d/'scores.npy')
    assert len(vals)==meta['n']and np.isfinite(vals).all()and vals.ndim==1
    pack={};ptr=0
    for (k,n)in zip(keys,meta['shapes']):
        assert n==len(data[k]['menu'])
        pack[k]=vals[ptr:ptr+n*n].reshape(n,n).astype(float);ptr+=n*n
    assert len(pack)==len(keys)and ptr==len(vals)
    return pack
def scores(model,area,shards=None):
    t=totals(model,area);vals={}
    for ix in (list(range(t))if shards is None else shards):vals.update(checked(model,area,ix,t))
    return vals
@dataclass
class Board:
    uid:str
    q:str
    n:int
    menu:tuple
    ids:np.ndarray
    valid:np.ndarray
    names:tuple
    def slots(self,nodes=None,typed=False):
        if nodes is None:return [(i,i)for i in range(len(self.menu))]
        return [(i,j)for i in sorted(nodes)for j in sorted(nodes)if i!=j and (not typed or self.valid[i,j])]
def boards(area,split,xs=None):
    if xs is None:xs=read(part(area,split,'tasks'))
    names=tuple(sorted(defs(area)))
    ix={name:i for i,name in enumerate(names)};n=len(ix)
    tools=defs(area)
    compatible=np.array([[bool(set(tools[i]['outputs'])&set(tools[j]['inputs']))for j in names]for i in names])
    result={}
    for u,x in xs.items():
        menu=tuple(x['menu']);local=np.array([ix[name]for name in menu])
        ids=local[:,None]*n+local[None,:]
        result[u]=Board(u,x['q'],x['n'],menu,ids,compatible[np.ix_(local,local)],names)
    return result
def oracle_menu(area,split,bs):
    sets=read(part(area,split,'wiring'))
    return {u:tuple(i for i,k in enumerate(b.menu)if k in sets[u])for u,b in bs.items()}
def references(area,split,bs):
    y=read(part(area,split,'y'));sets=oracle_menu(area,split,bs)
    out={}
    for u,b in bs.items():
        r=y[u];nodes=tuple((i,i)for i in sets[u])
        edges=tuple(sorted((b.menu.index(a),b.menu.index(c))for a,c in r['edges']))
        assert len(nodes)==b.n and len(edges)==b.n-1 and all(b.valid[e] for e in edges)
        assert sorted(b.menu[i]for i,i2 in nodes)==r['names']
        out[u]=dict(nodes=nodes,links=edges,group=r['group'],graph=r['signature'],kind=r['kind'])
    return out
def combine(parent,e):
    i,j=e
    a=parent[i];c=parent[j]
    if a==c:return False
    for k,v in parent.items():
        if v==c:parent[k]=a
    return True
@dataclass
class Menu:
    entries:tuple
    rank:int
    tree:bool=False
    def valid(self,z):
        if len(z)!=self.rank or len(set(z))!=self.rank or not set(z)<=set(self.entries):return False
        if self.tree:
            parent={k:k for e in z for k in e}
            return all(combine(parent,e)for e in z)
        return True
    def first(self,scores,required=(),blocked=(),order=None):
        has=set(required);skip=set(blocked)
        if has&skip or len(has)>self.rank:return None
        if not has<=set(self.entries):return None
        if order is None:order=sorted(self.entries,key=lambda e:(-scores[e],e))
        picked=[]
        if self.tree:parent={k:k for e in self.entries for k in e}
        for e in itertools.chain(sorted(has),(e for e in order if e not in has and e not in skip)):
            if len(picked)==self.rank:break
            if self.tree and not combine(parent,e):
                if e in has:return None
                continue
            picked.append(e)
        if len(picked)!=self.rank or not has<=set(picked):return None
        return tuple(sorted(picked))
    def top(self,scores,k=1):
        """Best feasible bases, via disjoint prefix restrictions on the chosen items."""
        assert k>=1
        order=sorted(self.entries,key=lambda e:(-scores[e],e))
        q=[];counter=itertools.count()
        def push(force,exclude):
            z=self.first(scores,force,exclude,order)
            if z is not None:heapq.heappush(q,(-sum(scores[i]for i in z),z,next(counter),force,exclude))
        push((),())
        out=[]
        while q and len(out)<k:
            v,z,_,force,exc=heapq.heappop(q)
            out.append(z)
            if len(out)>=k:break
            cur=force
            for i in z:
                if i in force:continue
                push(cur,exc+(i,));cur+=(i,)
        assert len(set(out))==len(out)
        return out
    def exchanges(self,z):
        """Return (keep, outside) exchanges if z is a basis. Use the underlying cut in a tree."""
        assert self.valid(z)
        base=set(z);ans=[]
        for i in z:
            if self.tree:
                parent={k:k for e in z for k in e}
                for v in z:
                    if v!=i:assert combine(parent,v)
            for j in self.entries:
                if j in base:continue
                if self.tree and parent[j[0]]==parent[j[1]]:continue
                ans.append((i,j))
        return ans
def planner(board,law,nodes=None):
    if law=='node':return Menu(tuple(board.slots()),board.n)
    assert law in ('plain','typed','tree','typed_tree')
    assert nodes is not None and len(nodes)==board.n and len(set(nodes))==len(nodes)
    return Menu(tuple(board.slots(nodes,'typed'in law)),len(nodes)-1,'tree'in law)
def route_path(board,nodes,scores,typed=True):
    """Find the best directed linear chain, or report infeasibility."""
    entries=set(board.slots(nodes,typed))
    n=len(nodes);dp={}
    for i in range(n):
        dp[(1<<i,i)]=(0,())
    for mask in range(1,(1<<n)-1):
        for i in range(n):
            k=(mask,i)
            if k not in dp:continue
            best,links=dp[k]
            for j in range(n):
                if mask>>j&1:continue
                e=nodes[i],nodes[j]
                if e not in entries:continue
                v=mask|1<<j,j
                test=(best+scores[e],tuple(sorted(links+(e,))))
                if v not in dp or test[0]>dp[v][0]or(test[0]==dp[v][0]and test[1]<dp[v][1]):dp[v]=test
    choices=[(-s,y)for (mask,i),(s,y)in dp.items()if mask==(1<<n)-1]
    return min(choices)[1]if choices else None
def objective(z,scores):return sum(scores[e]for e in z)
def test():
    rng=np.random.default_rng(276)
    count=0
    for k in range(2,6):
        for _ in range(15):
            entries=tuple(e for e in itertools.permutations(range(k),2)if rng.random()<0.65)
            val=rng.normal(size=(k,k))
            for tree in (False,True):
                menu=Menu(entries,k-1,tree)
                allz=[v for v in itertools.combinations(entries,k-1)if menu.valid(v)]
                allz.sort(key=lambda z:-objective(z,val))
                assert menu.top(val,6)==allz[:6]
                for v in allz[:2]:
                    want={(e,i)for e in v for i in entries if i not in v and menu.valid((set(v)-{e})|{i})}
                    assert set(menu.exchanges(v))==want
                count+=1
            b=Board('','',k,tuple(range(k)),val,np.array([[(i,j)in entries for j in range(k)]for i in range(k)]),())
            paths=[tuple(sorted(zip(p,p[1:])))for p in itertools.permutations(range(k))]
            feasible=[v for v in paths if set(v)<=set(entries)]
            solution=route_path(b,list(range(k)),val)
            assert solution==(max(feasible,key=lambda z:objective(z,val))if feasible else None)
    print('graph checks',count,'top six, exchange test, exact chain')
if __name__=='__main__':test()
