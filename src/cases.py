"""Access common audit cohorts from a fixed model score archive. Do not pass truth to planners."""
from dataclasses import dataclass
import numpy as np
from stats_io import *
import audit_runs as ar
import human
import wmt_data as wd


@dataclass
class Cases:
    key:dict
    mu:np.ndarray
    targets:dict
    pair:np.ndarray
    D:np.ndarray

    @property
    def n(self):return len(self.D)
    @property
    def q(self):return int(np.sqrt(self.mu.shape[1]))
    @property
    def edge(self):return self.q*self.pair[:,0]+self.pair[:,1]
    @property
    def vertices(self):return self.pair+np.array([0,self.q])
    @property
    def log(self):return self.vertices[np.arange(self.n),self.D]

    def check(self):
        assert (self.mu>=0).all() and np.allclose(self.mu.sum(1),1.)
        assert (self.mu[np.arange(self.n),self.edge]>0).all()
        assert all(f.shape==self.mu.shape for f in self.targets.values())
        assert self.pair.shape==(self.n,2) and np.isin(self.D,[0,1]).all()
        return self

    def with_mu(self,mu):
        return Cases(self.key,mu,self.targets,self.pair,self.D).check()


def route(name,seed,model='olmo1',mix=.05):
    log,y,_,_=ar.eval_data(name)
    pred=ar.predictions(name,seed,model)
    D=np.array([x['D'] for x in log],dtype=int)
    mu=ar.masses(ar.route_edges(log),pred['z'],mix)
    key=dict(dataset=name,split='test',model=model,seed=seed,change='version')
    case=Cases(key,mu,ar.functions(pred),y,D).check()
    assert np.array_equal(case.log,np.array([x['D']*3+x['logged'] for x in log]))
    return case


def comonotone(p):
    """Quantile coupling of two discrete ordinal laws."""
    right=np.cumsum(p,axis=2)
    left=np.maximum(0.,right-p)
    u=np.minimum(right[:,0,:,None],right[:,1,None,:])
    l=np.maximum(left[:,0,:,None],left[:,1,None,:])
    v=np.maximum(0.,u-l)
    assert np.allclose(v.sum(1),p[:,1]) and np.allclose(v.sum(2),p[:,0])
    return v.reshape(len(p),-1)


def coupled(p,rho=0.,smooth=.05):
    n,d,q=p.shape
    assert 0<=rho<=1 and 0<smooth<=1 and d==2
    return (1-smooth)*((1-rho)*human.product(p)+rho*comonotone(p))+smooth/q**2


def ratings(name,seed,model='olmo1',split='development',rho=0.,smooth=.05):
    for c in human.cohort(name,model,seed,split):
        key=dict(dataset=name,split=split,model=model,seed=seed,change=c.key['change'])
        mu=c.posterior(smooth)
        if rho and (c.mu>0).all():
            mu=coupled(c.p['one'],rho,smooth)
        yield Cases(key,mu,c.targets(),c.pair,c.assignment).check()


def wmt_targets(n):
    z={'regression':[0.,1.,0.,0.],'improvement':[0.,0.,1.,0.],
       'net':[0.,1.,-1.,0.],'change':[0.,1.,1.,0.],'neither':[1.,0.,0.,0.]}
    return {k:np.broadcast_to(x,(n,4)) for k,x in z.items()}


def wmt_rows(split):
    return wd.load_inputs(split),wd.labels(split)


def wmt_proxy(split,model,seed):
    if model=='uniform':return None
    path,=(f.parent for f in RUNS.glob(f'wmt_{model}_{seed}_*/complete.json'))
    assert load(path/'complete.json')['evals'][split]['digest']==digest(wd.DATA/split/'inputs.jsonl.gz')
    with np.load(path/f'{split}.npz') as z:probs=z['p'].astype(float)
    return probs[:,2]/probs.sum(1)


def wmt(split,model='uniform',seed=0,rho=0.,smooth=.05):
    rows,answers=wmt_rows(split)
    prob=wmt_proxy(split,model,seed)
    for old,new in wd.PAIRS[split[:2]]:
        i,j,_=wd.pair_idx(rows,old,new)
        n=len(i)
        D=np.random.default_rng(784021).integers(2,size=n)
        if model=='uniform':mu=np.full((n,4),.25)
        else:mu=coupled(human.binary(np.stack((prob[i],prob[j]),1)),rho,smooth)
        key=dict(dataset='wmt',split=split,model=model,seed=seed,change=old+'-to-'+new)
        pair=np.stack((answers['y'][i,0],answers['y'][j,0]),1)
        yield Cases(key,mu,wmt_targets(n),pair,D).check()


def main_task(c):
    return {'wmt':'regression','clinc':'flip_num','bank':'flip_num'}.get(c.key['dataset'],'joint')


def stream(subset,models=('olmo1',),seeds=(11,23,47),hold=False):
    if subset=='wmt0':
        for split in wd.SPLITS:yield from wmt(split)
        return
    for model in models:
        for seed in ([11] if model=='olmo7' else seeds):
            if subset=='routes':
                for dataset in ('clinc','bank'):yield route(dataset,seed,model)
            elif subset=='wmt':
                for split in wd.SPLITS:yield from wmt(split,model,seed)
            else:
                for split in (['development','validation'] if hold else ['development']):
                    yield from ratings(subset,seed,model,split)
