"""Evaluate exact conditional estimation error against full paired truth kept outside the audit design."""
from stats_io import *
from audit import Audit
from route_stats import eval_data,runs
import routes as r
from collections import Counter
import argparse
import gzip
import time


ARMS=('observed','paired','partial','static')
SEEDS=(11,23,47)
BUDGETS=(.002,.005,.01,.02,.05,.10,.25)
TARGETS=('flip_num','threshold95','rank','contrast','both','flip_denom')


def predictions(dataset,seed,model='olmo1'):
    dirs={load(d/'args.json')['arm']:d for d in runs()
          if d.name.startswith(f'route_{dataset}_{model}_{seed}_')}
    assert set(ARMS)<=set(dirs),(dataset,seed,dirs.keys())
    pred={}
    for arm in ARMS:
        with np.load(dirs[arm]/'pred.npz') as buf:
            pred[arm]=buf['normal'].argmax(2)
            if arm=='partial':pred['z']=buf['normal_z'].astype(float)
    return pred


def route_edges(log):
    return np.array([[3*i+j for i,j in zip(x['prior'],r.governing(x,1))] for x in log])


def encode(g):
    return g[:,0]*3+g[:,1]


def masses(edges,proxy,mix):
    # Each row can be supported on a different graph.
    weights=(1-mix)*(proxy/proxy.sum(1,keepdims=True))+mix/proxy.shape[1]
    mass=np.zeros((len(edges),9))
    np.add.at(mass,(np.arange(len(edges))[:,None],edges),weights)
    assert np.allclose(mass.sum(1),1.)
    return mass


def functions(pred):
    flip=(np.arange(9)//3!=np.arange(9)%3)[None,:]
    J={k:(encode(pred[k])[:,None]==np.arange(9)).astype(float) for k in ARMS}
    return {
        'flip_num':J['observed']*flip,
        'threshold95':(J['observed']-.95)*flip,
        'rank':(J['observed']-J['paired'])*flip,
        'contrast':(J['observed']-J['static'])*flip,
        'both':J['observed'],
        'flip_denom':np.broadcast_to(flip,J['observed'].shape).astype(float)}


def rmse(var):
    return np.sqrt(np.mean(var)/len(var))


def design(stats,truth,endpoint,target,base,budgets,full,emit):
    N=len(truth)
    I=np.arange(N)
    e=encode(truth)
    assert stats.used[I,e].all()
    y=stats.f[I,e]
    true_endpoint=np.stack([truth[:,0],3+truth[:,1]],axis=1)
    def get(vec):return np.take_along_axis(vec,true_endpoint,axis=1)
    def at_label(vec):return vec[I,endpoint]
    amb=stats.ambiguous
    cc=stats.cycle_energy()
    widths=at_label(stats.maximum)-at_label(stats.minimum)
    assert (widths>=0).all()
    diag=dict(**base,task=target,truth=float(y.mean()),n=N,possible=stats.ambiguous.any(1).mean(),
              cycles=(cc>1e-14).mean(),mean_cycle=cc.mean(),ambiguous=get(amb).mean(),
              actual_ambiguous=at_label(amb).mean(),log_lower=at_label(stats.minimum).mean(),
              log_upper=at_label(stats.maximum).mean(),resolvable=(cc<=1e-14).mean(),
              naive_log=at_label(stats.mean).mean(),naive_exp=get(stats.mean).mean())
    experiments=[]
    for p in budgets:
        kinds=['fixed','relevant','ambiguous','conditional','record'] if full else ['fixed','conditional']
        if full and p==.02:kinds+=['spectral']
        for kind in kinds:
            rates=stats.rates(stats.fixed_alloc(p)) if kind=='spectral' else stats.rates(p,kind)
            rule=stats.optimal(rates)
            v=stats.optimal_variance(rule)
            row=dict(**base,task=target,budget=p,allocation=kind,n=N,truth=float(y.mean()),
                     proxy_cost=stats.expected_cost(rates),expected_cost=get(rates).mean(),
                     given_log_cost=at_label(rates).mean(),max_bias=stats.check(rule),
                     graph_rmse=rmse(v[I,e]),graph_ref_rmse=rmse((stats.mu*v).sum(1)),
                     max_abs_paired=np.abs(rule.both[stats.used]).max(),
                     max_abs_single=np.abs(rule.one[stats.mass>0]).max())
            if not np.any((rates==0)&stats.ambiguous):
                va=stats.aipw_variance(rates)
                row['aipw_rmse']=rmse(va[I,e])
                row['aipw_ref_rmse']=rmse((stats.mu*va).sum(1))
                assert row['graph_ref_rmse']<=row['aipw_ref_rmse']+1e-8
            if kind=='fixed':
                vv=stats.variance_curve(p)
                assert np.allclose(vv,(stats.mu*v).sum(1),rtol=1e-6,atol=1e-7)
                row['paired_only_rmse']=rmse(y*y*(1-p)/p)
            if p==.02 and base['smooth']==.05 and kind in ('fixed','conditional'):
                emit(**base,task=target,allocation=kind,f=y,one=at_label(rule.one),two=rule.both[I,e],
                    query=at_label(rates),log_endpoint=endpoint,graph_var=v[I,e],aipw_var=va[I,e],
                    expected_q=get(rates).mean(1),given_log_aipw=at_label(stats.mean),
                    gmin=at_label(stats.minimum),gmax=at_label(stats.maximum),cyclic=cc>1e-14)
            experiments.append(row)
    return diag,experiments


def run(dataset,seed,out,full=False):
    log,gold,_,_=eval_data(dataset)
    pred=predictions(dataset,seed)
    endpoint=np.array([3*x['D']+x['logged'] for x in log],dtype=int)
    edges=route_edges(log)
    diagnostic=[];rows=[]
    def save(**z):
        path=out/f"{z['dataset']}_{z['seed']}_{z['task']}_{z['allocation']}.npz"
        np.savez_compressed(path,**z)
    for mix in ([.05,1.] if full else [.05]):
        mu=masses(edges,pred['z'],mix)
        for k,f in functions(pred).items():
            st=time.monotonic()
            a=Audit(mu,f)
            diag,data=design(a,gold,endpoint,k,dict(dataset=dataset,seed=seed,smooth=mix),
                             BUDGETS if full and mix<1 else [.02],full and mix<1,save)
            diagnostic.append(diag);rows+=data
            m=data[0] if len(data)==2 else next(q for q in data if q['budget']==.02 and q['allocation']=='fixed')
            cond=next(q for q in data if q['budget']==.02 and q['allocation']=='conditional')
            print(dataset,seed,mix,k,'truth/need/has_cycle, fixed ratio and adaptive ratio',
                  *[round(v,5) for v in [diag['truth'],diag['ambiguous'],diag['cycles'],
                    m['graph_rmse']/max(1e-10,m['aipw_rmse']),
                    cond['graph_rmse']/max(1e-10,cond['aipw_rmse'])]],'time',round(time.monotonic()-st,2))
    return diagnostic,rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--names',nargs='+',default=['clinc','bank'])
    p.add_argument('--full',action='store_true')
    p.add_argument('--suffix',default='pilot')
    a=p.parse_args()
    folder=RES/('audit_'+a.suffix)
    folder.mkdir(exist_ok=True)
    diags=[];rows=[]
    for dataset in a.names:
        for s in a.seeds:
            d,rw=run(dataset,s,folder,a.full)
            diags+=d;rows+=rw
            write(f'audit_{a.suffix}/diagnostics.csv',diags)
            write(f'audit_{a.suffix}/errors.csv',rows)


if __name__=='__main__':main()
