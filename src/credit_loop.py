"""314. Supply cross-fitted credit for the otherwise unchanged 305 runner and verifier."""
import os
os.environ['OPENBLAS_CORETYPE']='HASWELL'
import numpy as np
from copy import copy
from pathlib import Path
from types import SimpleNamespace
import argparse,sys
import teach_state as original
from credit_graph import dataset,folded,score,measure,MODES
from port_live import terms,ROOT
def ingredients():
    return original.ingredients()+[ROOT/'src'/(x+'.py')for x in ('rewrite_jac','credit_graph','credit_loop')]+[ROOT/'notes'/x for x in ('311_response.md','313_after_pre.md','314_transfer_pre.md')]
def label(q):
    return f'live314_{q.size}_{q.area}_{q.policy}_{q.deploy}_{q.cost}_{q.acquire}_{q.seed}_{q.tag}'
def pre(q):
    h=copy(q);h.policy='portable'
    return h
def exposure(q,serve=False):
    return original.exposure(pre(q),serve)
def refresh(q,meta,cache,served=False):
    return original.refresh(pre(q),meta,cache,served)
def choose(q,meta,result,idx):
    rng=np.random.default_rng(q.seed+1009*idx)
    t={k:v['t']for k,v in result.raw.items()}
    assert all(np.all(x['known'])for x in result.raw.values())
    views=dataset(meta,q.fold)
    strategy=folded(meta,views,terms(q),t,q.alpha,margin=q.margin,loss=q.goal)
    sides=[list(m.plans)for m in views[0]]
    tickets={};stats={};params={};dists={}
    for i,k in enumerate(MODES):
        f=meta.channels[k].f
        z=strategy[k]
        mass=score(strategy,q.policy,k)
        assert np.isfinite(mass).all()
        a,b=f.pos,f.neg
        slope=result.models[k].spec.floor*(1.-t[k]**2)/result.cal[i][1]
        raw=result.raw[k]['raw']
        sign=np.where(mass>=0.,1.,-1.)
        weights=abs(mass)
        if q.loss=='anchor':weights*=slope[a]+slope[b]
        use=q.policy
        if float(weights.sum())<1.e-12:
            weights=f.p.within()
            use='uniform'
            sign[:]=1.
        prob=weights/weights.sum()
        mix=(1.-q.explore)*prob+q.explore*f.p.within()/f.n
        dist=np.cumsum(mix)
        dists[k]=dist/dist[-1]
        share=slope[a]/np.maximum(slope[a]+slope[b],1.e-24)
        params[k]=np.stack([raw[a],raw[b],share,sign],axis=1)
        stats[k]=dict(used=use,**measure(z.direct,z.correct),pulls=int(len(mass)),ess=1./float(mix@mix),
              negative=float(mix[sign<0].sum()),tasks=f.n,folds=z.notes)
        tickets[k]=dict(direct=z.direct.tolist(),correction=z.correct.tolist())
        print('credit',idx,k,q.policy,*[round(stats[k][v],4)for v in ('direct','response','reversal','negative','cosine','ess')],flush=True)
    batches=[];draws=[]
    for step in range(q.steps):
        k=MODES[step%2];f=meta.channels[k].f
        unif=rng.random(q.pairs)
        draws.append(unif.tolist())
        ix=np.searchsorted(dists[k],unif,side='right')
        batch=[f.p.pairs[j]for j in ix]
        batches.append(dict(mode=k,step=step,index=ix.tolist(),pairs=[[u,list(a),list(b)]for u,a,b in batch],
            kind='signed'if q.loss=='anchor'else'signedpair',params=params[k][ix].tolist()))
    return dict(batches=batches,selectors=stats,cdf={k:v.tolist()for k,v in dists.items()},
          draws=draws,proxy=sides,evidence=tickets)
def validate(q,idx,plan,expected):
    original.validate_draws(q,idx,plan,expected)
    assert plan['proxy']==expected['proxy']
    for k,r in plan['evidence'].items():
        for t,v in r.items():
            assert np.allclose(v,expected['evidence'][k][t],rtol=1.e-6,atol=1.e-7),(idx,k,t)
def train_loss(z,kind,params):
    from torch.nn import functional as F
    x=(z[:,1]-z[:,0]).reshape(-1,2)
    lo,hi,p,sign=params.T
    if kind=='signedpair':return F.softplus(.5+sign*(x[:,1]-x[:,0])).mean()
    assert kind=='signed'
    return 2.*(p*F.softplus(sign*(lo-x[:,0]))+(1.-p)*F.softplus(sign*(x[:,1]-hi))).mean()
def bind(mod):
    """Explicit, process-local injection into the immutable 305 experiment driver."""
    for key in ('label','ingredients','choose','exposure','refresh'):
        assert getattr(mod,key) is getattr(original,key)
        setattr(mod,key,globals()[key])
    if hasattr(mod,'validate_draws'):mod.validate_draws=validate
    if hasattr(mod,'train_loss'):mod.train_loss=train_loss
def config():
    p=argparse.ArgumentParser()
    p.add_argument('size',choices=['1','7']);p.add_argument('area',choices=['m','h'])
    p.add_argument('policy',choices=['signed','direct','clipped','magnitude'])
    p.add_argument('cost',choices=['normal','loose','free','high'])
    p.add_argument('tag')
    p.add_argument('--steps',type=int,default=24);p.add_argument('--pairs',type=int,default=16)
    p.add_argument('--seed',type=int,default=299);p.add_argument('--lr',type=float,default=3.e-5)
    p.add_argument('--price',type=float,default=.003);p.add_argument('--program',type=float,default=.25);p.add_argument('--memory',type=float,default=4.)
    p.add_argument('--alpha',type=float,default=1.);p.add_argument('--fold',type=int,default=313)
    p.add_argument('--margin',type=float);p.add_argument('--goal',choices=['logit','square'],default='square')
    p.add_argument('--loss',choices=['anchor','pair'],default='anchor');p.add_argument('--checkpoints',action='store_true')
    p.set_defaults(deploy='portable',acquire='full',cal=96,batch=64,dense=False,device='fast',explore=0.)
    a=p.parse_args()
    assert a.steps>=2 and a.steps%2==0 and a.pairs>=1
    return a
def execute():
    if sys.argv[1]=='check':
        import teach_grade as mod
        bind(mod)
        for arg in sys.argv[2:]:
            m,a,k,c,t,seed=arg.split(',')
            mod.evaluate(SimpleNamespace(size=m,area=a,policy=k,cost=c,tag=t,seed=int(seed),acquire='full',deploy='portable'))
    else:
        import teach_loop as mod
        bind(mod)
        mod.run(config())
if __name__=='__main__':execute()
