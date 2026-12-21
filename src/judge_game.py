"""Replay engine for the adjudication study. Keep outcome tables and deployment labels apart."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from solver_data import ROOT,OUT,path,read,sha,hashid
from solver_prompts import ROLES
sys.path.append(str(ROOT/'.skillscipy'))
from lesson_flow import topology,margins,flat,optimize,order_flow,pl
from lesson_twin import couple_order,verify
N=len(ROLES)
TEXT=(1,2,3)
TOOL=(4,5)
PAIRS=[(i,j) for i in TEXT for j in TOOL]
def opposite(i):
    return TOOL if i in TEXT else TEXT if i in TOOL else ()
def as_array(pilot,key):
    return np.array([[v[key]for v in row] for row in pilot.values()])
def data(m,split):
    f=OUT/f'sim257_{m}_{split}.json'
    h=read(f.with_suffix('.sha'))['sha']
    assert h==sha(f)
    grid=read(f)
    qs=read(path('dev' if split=='v0'else split,'tasks'))
    if split=='v0':
        assert list(grid)==list(qs)[:320]
        assert all('pass'not in z for cells in grid.values()for z in cells)
        qs={k:qs[k]for k in grid}
    else:assert list(grid)==list(qs)
    return qs,grid,h

class World:
    def __init__(self,m,split='learn'):
        self.__questions,self.__grid,self.digest=data(m,split)
        self.keys=list(self.__questions)
    def episodes(self,keys,f,seed):
        # Paired simulation. Conditioning on length is only used here, never by the learner.
        for k in keys:
            cells=self.__grid[k]
            hit=sum(1<<j for j,r in enumerate(cells)if r['pass'])
            uniform=np.random.default_rng(int(hashid(f'length/{seed}/{k}')[:14],16)).random(N+1)
            trace=[cells[j]for j in couple_order(f,hit,uniform)]
            assert not any(x['pass']for x in trace[:-1])and bool(hit)==trace[-1]['pass']
            yield dict(uid=k,q=self.__questions[k],trace=trace)
def example(ep):
    rows=ep['trace']
    win=rows[-1]
    if not win['pass']:return None
    i=ROLES.index(win['role'])
    errors={x['role']:x for x in rows[:-1]if x['pred']is not None}
    for j in opposite(i):
        if ROLES[j]in errors:
            fail=errors[ROLES[j]]
            assert win['pred']is not None and fail['pred']!=win['pred'] and not fail['pass']
            return (ep['uid'],i,j)
    return None
def stats(episodes):
    count=Counter()
    for x in episodes:
        count['subjects']+=1
        count['solved']+=int(x['trace'][-1]['pass'])
        count['first']+=int(x['trace'][0]['pass'])
        for z in x['trace']:
            count['calls']+=1
            count['decoded']+=z['generated']
            count['input']+=z['inp']
        t=example(x)
        count['pairs']+=int(t is not None)
        count['wins_tool']+=int(t is not None and t[1]in TOOL)
    return dict(count)
def compact(episodes):
    return [[x['uid'],[ROLES.index(t['role'])for t in x['trace']]]for x in episodes]

def price_index(grid):
    """Sparse indicator tensor for eligible terminal examples. k,i,j = context, winner, failed role."""
    H=as_array(grid,'pass')
    B=as_array(grid,'pred')!=None
    masks,bits,memb,depth,s,a,t=topology(N)
    clear=((H@bits)[:,None]&masks)==0
    ans=[]
    for i in range(1,N):
        active=clear&H[:,i,None]&~memb[:,i]
        for j in opposite(i):
            use=active&B[:,j,None]&memb[:,j]
            row,start=np.where(use)
            ans.extend((k,S,i,j)for k,S in zip(row,start))
            active=active&~use
    return tuple(np.array(ans,int).T)
def scores_for_edges(index,amount,n):
    k,s,i,j=index
    prices=np.zeros_like(flat(N))
    np.add.at(prices,(s,i),amount)
    return prices/n
def rates(memory):
    """One-step, direction-specific frequency estimates with symmetric shrinkage."""
    a=np.ones((N,N))*2.
    for uid,i,j in memory:a[i,j]+=1
    return a/(a+a.T)
class Compiler:
    def __init__(self,pilot):
        self.index=price_index(pilot)
        self.n=len(pilot)
        self.pilot=pilot
        self.hits=as_array(pilot,'pass')
        self.success=self.hits.mean(0)
        self.base=flat(N)
        self.static=scores_for_edges(self.index,1.,self.n)
        self.pos=[(list(pilot)[k],int(i),int(j))for k,i,j in sorted(set(zip(self.index[0],*self.index[2:])))]
    def compile(self,mode,history=(),scores=None):
        p=self.static
        if mode=='random':f=self.base
        elif mode=='gain':f=optimize(p)
        elif mode=='avoid':f=optimize(-p)
        elif mode in ('best','tool','text'):
            priority=self.success+(np.arange(N)>=4)*{'best':0,'tool':1,'text':-1}[mode]
            f=order_flow([np.argsort(-priority,kind='stable')])
        elif mode in ('adaptive','memory','weights'):
            k,s,i,j=self.index
            surprise=1.-rates(history)[i,j]
            if mode!='memory':
                diff=scores[k,i]-scores[k,j]
                hard=1./(1.+np.exp(np.clip(diff,-30.,30.)))
                assert np.isfinite(hard).all()
            value={'memory':surprise}
            if mode!='memory':
                value['weights']=hard
                value['adaptive']=(hard+surprise)*.5
            p=scores_for_edges(self.index,.1+value[mode],self.n)
            f=optimize(p)
        else:raise ValueError(mode)
        if mode not in ('best','tool','text'):verify(f,self.base)
        return f,p
def check(m):
    q,grid,h=data(m,'pilot')
    p=Compiler(grid)
    world=World(m,'init')
    print(m,'pilot contrasts',len(p.pos))
    for mode in ('random','gain','avoid','best','tool','text','adaptive','weights','memory'):
        f,price=p.compile(mode,[],np.zeros_like(p.hits,float))
        logs=list(world.episodes(world.keys,f,257))
        assert abs((p.static*f).sum()-np.mean([sum(f[S,i]for t,S,i,j in zip(*p.index)if t==r)
                                             for r in range(p.n)]))<1e-8
        print(mode,round((p.static*f).sum(),4),stats(logs))
if __name__=='__main__':check(sys.argv[1])
