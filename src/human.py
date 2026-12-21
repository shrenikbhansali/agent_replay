"""Score only after fitting. Audit planning receives model probability vectors, no hidden labels."""
from stats_io import *
import rubric_data as rd
import judgment_data as jd
from audit import Audit
from dataclasses import dataclass
import argparse
from functools import lru_cache

SPLITS=('development','validation')
CHANGES=('strict','criterion','quality_length','additional')
RATES=(.002,.005,.01,.02,.05,.1,.25)


@dataclass
class Cohort:
    key:dict
    pair:np.ndarray
    p:dict
    mu:np.ndarray
    assignment:np.ndarray

    @property
    def q(self):
        return self.p['one'].shape[-1]

    @property
    def edge(self):
        return self.q*self.pair[:,0]+self.pair[:,1]

    def posterior(self,smooth):
        support=self.mu>0
        return (1-smooth)*self.mu+smooth*support/support.sum(1,keepdims=True)

    def metrics(self):
        y=self.pair
        ch=y[:,0]!=y[:,1]
        def avg(x):return float(np.mean(x)) if len(x) else None
        for k,p in self.p.items():
            pred=p.argmax(2)
            good=(y==pred)
            if self.q==3:
                decisive=(y!=1).all(1)
            else:decisive=np.ones(len(y),dtype=bool)
            yield dict(**self.key,arm=k,n=len(y),nflip=int(ch.sum()),positive0=avg(y[:,0]==self.q-1),
                  positive1=avg(y[:,1]==self.q-1),n_decisive=int(decisive.sum()),
                  stable=avg(good[:,0]),post=avg(good[:,1]),joint=avg(good.all(1)),
                  F=avg(good[ch].all(1)),R=avg(good[~ch].all(1)),
                  change_rate=avg(ch),model_change=avg(pred[:,0]!=pred[:,1]),
                  joint_decisive=avg(good[decisive].all(1)),changed_decisive=avg(good[ch&decisive].all(1)),
                  brier=avg(((p-np.eye(self.q)[y])**2).sum(2)))

    def targets(self):
        q=self.q
        e=np.arange(q*q)
        changed=(e//q!=e%q).astype(float)
        J={k:(v.argmax(2)@np.array([q,1])[:,None]==e).astype(float) for k,v in self.p.items()}
        comparator='paired' if 'paired' in J else 'all'
        scores={'joint':J['one'],'flip_num':J['one']*changed,'flip_denom':np.broadcast_to(changed,self.mu.shape),
                'rank':J['one']-J[comparator],'threshold50':(J['one']-.5)*changed}
        return scores


def product(p):
    return (p[:,0,:,None]*p[:,1,None,:]).reshape(len(p),-1)


def binary(x):
    return np.stack([1-x,x],axis=-1)


def rubric_pair(z,key):
    h,c,v=z.T
    old=h>=3
    new=dict(strict=h==4,criterion=c>=3,quality_length=(c>=3)&(v<=2),additional=old&(c>=3))[key]
    return np.stack((old,new),axis=-1).astype(int)


def normalize(p):
    p=np.maximum(p.astype(np.float64),1e-12)
    return p/p.sum(2,keepdims=True)


def rubric_predictions(p,key):
    h=p[:,0,3:].sum(1)
    c=p[:,1,3:].sum(1)
    v=p[:,2,:3].sum(1)
    new=dict(strict=p[:,0,4],criterion=c,quality_length=c*v,additional=h*c)[key]
    return binary(np.stack([h,new],axis=-1))


def rubric_prior(z,key):
    if key in ('criterion','quality_length'):return product(z)
    a,b=z[:,:,1].T
    return np.column_stack([1-a,np.zeros(len(a)),a-b,b])


def finished(name,model,seed):
    found={}
    for p in sorted(RUNS.glob(f'{name}_{model}_{seed}_*/complete.json')):
        cfg=load(p.parent/'args.json')
        assert cfg['mode'] not in found
        found[cfg['mode']]=p.parent
    return found


def cohort(name,model,seed,split):
    found=finished(name,model,seed)
    required=('one','all') if name=='rubric' else ('one','ipw','mixed','paired')
    assert all(mode in found for mode in required),(name,model,seed,list(found))
    z={}
    hashes=set()
    for k,d in found.items():
        tr=load(d/'training.json')
        hashes.add((tr.get('train_digest',tr.get('train_input_hash')),tr['order_hash'],tr['train_steps']))
        with np.load(d/(split+'.npz')) as a:z[k]=normalize(a['p'])
    assert len(hashes)==1
    key=dict(corpus=name,model=model,seed=seed,split=split)
    D=np.random.default_rng(113407 if split=='development' else 2870101).integers(2,size=len(z['one']))
    if name in ('judgment','utility'):
        y=jd.labels(split)['pair']
        assert y.shape==z['one'].shape[:2]
        yield Cohort(dict(**key,change='preference'),y,z,product(z['one']),D)
    elif name=='rubric':
        gold=rd.labels(split)['y']
        for k in CHANGES:
            p={m:rubric_predictions(v,k) for m,v in z.items()}
            y=rubric_pair(gold,k)
            mu=rubric_prior(p['one'],k)
            assert (mu>=0).all() and np.allclose(mu.sum(1),1)
            assert (mu[np.arange(len(y)),2*y[:,0]+y[:,1]]>0).all()
            yield Cohort(dict(**key,change=k),y,p,mu,D)
    else:raise ValueError(name)


def risk(cohort,out,full=False):
    c=cohort
    q=c.q;N=len(c.edge); ix=np.arange(N)
    V=c.pair+np.array([0,q])
    V0=V[ix,c.assignment]
    def at(vec):return vec[ix,c.edge]
    def ends(vec):return np.take_along_axis(vec,V,axis=1)
    def rms(v):return np.sqrt(np.mean(v)/N)
    def given(v):return v[ix,V0]
    for smooth in ([.05,1.] if full else [.05]):
        mu=c.posterior(smooth)
        for target,f in c.targets().items():
            key=dict(**c.key,smooth=smooth,task=target,n=N,truth=at(f).mean())
            audit=Audit(mu,f)
            cyc=audit.cycle_energy()>1e-13
            key.update(cyclic=cyc.mean(),need=ends(audit.ambiguous).mean(),
                       exact_given_log=given(audit.ambiguous).mean(),
                       possible_low=given(audit.minimum).mean(),possible_high=given(audit.maximum).mean(),
                       naive_given=given(audit.mean).mean(),naive_expected=ends(audit.mean).mean())
            design=['fixed','conditional']
            if full and smooth<1:design+=['record','relevant','ambiguous']
            for budget in ([0.]+list(RATES) if full and smooth<1 else [0.,.02]):
                if budget==0 and cyc.any():continue
                for kind in (design if budget>0 else ['fixed']):
                    rates=audit.rates(budget,kind)
                    sol=audit.optimal(rates)
                    vs=at(audit.optimal_variance(sol))
                    row=dict(**key,budget=budget,allocation=kind,proxy_cost=audit.expected_cost(rates),
                             expected_cost=ends(rates).mean(),cost_given_log=given(rates).mean(),
                             graph_rmse=rms(vs),max_bias=audit.check(sol),
                             max_single=np.abs(sol.one).max(),max_audited=np.abs(sol.both).max())
                    if budget>0 and not np.any((rates==0)&audit.ambiguous):
                        v1=at(audit.aipw_variance(rates))
                        row['aipw_rmse']=rms(v1)
                    else:v1=np.full_like(vs,np.nan)
                    if kind=='fixed' and budget>0:
                        row['ht_rmse']=rms(at(f)**2*(1-budget)/budget)
                    if smooth==.05 and budget==.02 and kind in ('fixed','conditional'):
                        fname='_'.join(str(v) for v in [*c.key.values(),target,kind])+'.npz'
                        np.savez_compressed(out/fname,f=at(f),log_endpoint=V0,query=given(rates),
                            one=given(sol.one),two=at(sol.both),graph_var=vs,aipw_var=v1,expected_q=ends(rates).mean(1),
                            given_log_aipw=given(audit.mean),gmin=given(audit.minimum),gmax=given(audit.maximum),cyclic=cyc)
                    yield row


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('corpus',choices=['rubric','judgment','utility'])
    ap.add_argument('model')
    ap.add_argument('seed',type=int)
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--suffix',default='')
    a=ap.parse_args()
    name=f'{a.corpus}_{a.model}_{a.seed}'+a.suffix
    out=RES/'human'/name
    out.mkdir(parents=True,exist_ok=True)
    scores=[];audits=[]
    for split in SPLITS:
        for c in cohort(a.corpus,a.model,a.seed,split):
            m=list(c.metrics());scores+=m
            print(name,split,c.key['change'],'n',m[0]['n'],'change rate',round(m[0]['change_rate'],3))
            for z in m:print(' ',z['arm'],*(round(z[k],3) if z[k] is not None else None for k in ['stable','post','joint','F','R']))
            for row in risk(c,out,a.full):
                audits.append(row)
                if row['task']=='joint' and row['budget'] in (0.,.02) and row['smooth']==.05:
                    print(row['allocation'],row['budget'],'J RMSE x100',round(row['graph_rmse']*100,4),
                         round(row.get('aipw_rmse',0.)*100,4),'cost',round(row['expected_cost'],4))
    write(f'human/{name}/scores.csv',scores)
    write(f'human/{name}/audits.csv',audits)


if __name__=='__main__':main()
