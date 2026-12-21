"""338. Strict positive-only refits with the same public features.
Restrict the likelihood to the approved subset. No placeholders are scored.
"""
from structmodel import Server,parameters,fit,sources,ROOT,sha,read,write,variants
from gifts import location,get,schedules,digest
from types import SimpleNamespace as NS
import os,sys,numpy as np,torch,time
from copy import copy

def files():return sources()+[ROOT/'src'/'gifts.py',ROOT/'src'/'giftfit.py',ROOT/'notes'/'338_transfer_pre.md']
def label(c,s,a,t):return f'gift338_{c}_{s}_{a}_{t}'
def subset(u,ix):
    idx=[u.names[i]for i in ix]
    blocks=[u.S[u.begin[i]:u.begin[i+1]] for i in ix]
    sizes=[len(z)for z in blocks]
    return NS(names=idx,boards=u.boards,grid=[u.grid[i]for i in ix],n=u.n[ix],local=[u.local[i]for i in ix],
              S=np.concatenate(blocks),rows=np.repeat(np.arange(len(ix)),sizes),begin=np.cumsum([0]+sizes))
class Subset:
    # Retain full publicly normalized weight and memory coordinates. Only authorized rows
    # occur in the likelihood. The Gram factor and input rescaling use unlabeled menus.
    def __init__(self,agent,ix):
        self.agent=agent
        self.b=NS(u=subset(agent.b.u,ix))
        self.device=agent.device
        self.f=agent.f
        self.n=agent.b.n
        self.blanks=lambda n,scale:agent.blanks(self.n,scale)
    def counts(self,n):self.agent.counts(self.n)
    def output(self,v,n,hi,scale):
        return self.agent.output(v,self.n,self.n,scale)
def run(c,s,a,tag):
    from lmcore import make_run,meta,now
    torch.manual_seed(338);torch.set_num_threads(3)
    tic=now()
    gift=get(c,a)
    dst=make_run(label(c,s,a,tag),NS(c=c,s=s,a=a,tag=tag),files())
    agent=Server(s,a)
    b=agent.b
    assert gift['order']==b.z['train']
    byid={u:i for i,u in enumerate(gift['order'])}
    info={};evals={}
    k,scale,extra=variants()['hit']
    for rule,j,col,plans in schedules(gift):
        key=f'{rule}_{j}_{col}'
        code=digest(plans);info[key]=code
        if code in evals:continue
        start=now()
        ids=np.array([byid[u]for u in plans])
        assert np.all(ids[1:]>ids[:-1])
        model=Subset(agent,ids)
        v,trace=fit(model,plans,np.ones(len(ids)),scale,k,extra,steps=60)
        params=parameters(agent,v,b.n,scale)
        drop=np.ones(b.n,bool);drop[ids]=False
        drift=abs(params['m'][drop]).max()
        assert drift<1.e-7
        params['m']=params['m'][ids]
        f=dst/(key+'.npz')
        np.savez_compressed(f,**params,trace=trace)
        action=agent.propose(v,b.n,b.total,scale)
        sig=write(dst/(key+'.json'),action)
        log=dict(key=key,hits=len(ids),steps=len(trace),dev=sig,state=sha(f),wall=now()-start,loss=float(trace[-1,0]),
             gradient=float(trace[-1,1]),outside=float(drift))
        evals[code]=log
        print('fit',len(evals),c,s,a,key,len(ids),round(log['loss'],2),round(log['wall'],2),round(now()-tic,2),flush=True)
    record=dict(job=os.environ['SLURM_JOB_ID'],gift=sha(location(c,a)),base=b.cert,info=info,evals=evals,
         elapsed=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',record)
    print('complete',c,s,a,len(evals),round(record['elapsed'],2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
