"""316. Make each verification a persistent source of training evidence for the external policy."""
import os
os.environ['OPENBLAS_CORETYPE']='HASWELL'
import argparse,sys,numpy as np
from types import SimpleNamespace
from pathlib import Path
from port_live import ROOT,MODES,terms,blocks,fit_pair,hashed,transform
import teach_state
def name(q):
    return f'write316_{q.size}_{q.area}_{q.policy}_{q.record}_{q.deploy}_{q.cost}_{q.rounds}_{q.seed}_{q.tag}'
def codes():
    return teach_state.ingredients()+[ROOT/'src'/'writes.py',ROOT/'notes'/'316_writes_pre.md']
def cal(keys,cache,n,mode):
    ids=hashed(keys,n)
    v=cache.get([keys[j]for j in ids],'calibration_'+mode)
    return float(np.mean(v)),max(.01,float(np.std(v)))
class History:
    def __init__(self):self.log={k:{}for k in MODES}
    def refresh(self,q,meta,cache,served=False):
        if q.record=='fresh':return teach_state.refresh(q,meta,cache,served)
        # At acquisition add new action scores using the current model, or zeros for an explicit blind control.
        if served:
            assert list(meta.plans)==self.keys
            b=self.current
            s=[cal(meta.channels[k].coords,cache,q.cal,k)for k in MODES]
            return SimpleNamespace(models=b.models,cal=s,history=b.history,raw=b.raw,state=b.state)
        self.keys=list(meta.plans)
        models={};scale=[];access={};status={}
        params=terms(q);alpha=q.alpha if q.deploy=='portable'else 0.
        for k in MODES:
            f=meta.channels[k];keys=f.coords
            log=self.log[k]
            assert set(log)<=set(keys)
            fresh=[c for c in keys if c not in log]
            acted=[c for c in fresh if c in cache.values]
            # Use the common initial scale and the preceding issuance scale for later arrivals.
            if not log:center=cal(keys,cache,q.cal,k)
            else:
                center=self.last[k]
            if q.record=='arrival':cache.get(fresh,'capture_'+k)
            for c in fresh:
                log[c]=float(transform(cache.values[c],center))if c in cache.values and q.record!='zero'else 0.
            v=np.array([log[c]for c in keys])
            try:s=fit_pair(f.f,f.A,v,params,alpha,limit=1800)
            except AssertionError:s=fit_pair(f.f,f.A,v,params,alpha,limit=5500,tol=2.e-14)
            models[k]=s;scale.append(center)
            access[k]=dict(t=v,raw=v,known=np.ones(len(v),bool))
            status[k]=[dict(n=len(v),new=len(fresh),acting_known=len(acted),captured=sum(c in cache.values for c in fresh),
                 constant=sum(log[c]==0. for c in fresh),steps=s.stats['steps'],rel=s.stats['rel'])]
        self.current=SimpleNamespace(models=models,cal=scale,history=status,raw=access,state=meta.issue(models))
        return self.current
    def call(self,q,meta,cache,served=False):
        value=self.refresh(q,meta,cache,served)
        if served:self.last=dict(zip(MODES,value.cal))
        return value

def setup(mod,q):
    h=History()
    mod.label=name;mod.ingredients=codes
    mod.refresh=h.call
    mod.blocks=lambda stream:blocks(stream,q.rounds)
def parser():
    p=argparse.ArgumentParser()
    p.add_argument('size',choices=['1','7','13']);p.add_argument('area',choices=['m','h'])
    p.add_argument('record',choices=['fresh','arrival','visible','zero'])
    p.add_argument('policy',choices=['uniform','hard','portable'])
    p.add_argument('deploy',choices=['portable','live'])
    p.add_argument('cost',choices=['normal','loose','high','free'])
    p.add_argument('rounds',type=int,choices=[4,8,12,16,24]);p.add_argument('tag')
    p.add_argument('--seed',type=int,default=299);p.add_argument('--pairs',type=int,default=16)
    p.add_argument('--price',type=float,default=.003);p.add_argument('--alpha',type=float,default=1.)
    p.add_argument('--lr',type=float,default=3.e-5);p.add_argument('--memory',type=float,default=4.)
    p.add_argument('--program',type=float,default=.25);p.add_argument('--nsteps',type=int,default=96)
    p.add_argument('--device',choices=['bucket','fast'],default='fast')
    p.set_defaults(batch=64,cal=96,dense=False,checkpoints=False,loss='pair',acquire='full',explore=0.)
    a=p.parse_args()
    a.steps=a.nsteps//a.rounds
    assert a.steps*a.rounds==a.nsteps and a.steps%2==0
    assert a.policy!='portable'or a.deploy=='portable'
    return a
def main():
    if sys.argv[1]=='check':
        import teach_grade as mod
        for line in sys.argv[2:]:
            m,a,w,p,d,c,n,t,s=line.split(',')
            q=SimpleNamespace(size=m,area=a,record=w,policy=p,deploy=d,cost=c,rounds=int(n),tag=t,seed=int(s))
            setup(mod,q);mod.evaluate(q)
    else:
        import teach_loop as mod
        a=parser()
        setup(mod,a)
        mod.run(a)
if __name__=='__main__':main()
