"""Assessment of judge transfer, including prompt-matched protocol changes."""
from pathlib import Path
from itertools import combinations
import sys,json,os
from fractions import Fraction as Q
import numpy as np
from rank2.generator_test import source,read,TASKS,sha,LOCK,save,forecast,masks
from rank2.trajectory import describe,exact
from rank2.transfer_score import simultaneous,exact_signs
from rank2.utility import utility,auc

def percentile(v):
    return dict(ci95=np.quantile(v,[.025,.975]).tolist(),
                ci9875=np.quantile(v,[.00625,.99375]).tolist())

def g(a):
    return a[...,0,:]-a[...,1,:]

def contrast_tests(x,seed):
    y=x.y;s=x.s
    c=describe(y,s,x.models,x.strata)
    v=auc(y,s);c['auc']=np.nanmean(v,axis=0).tolist()
    u=np.array(c['utility'])
    p,_,_,_,_,w=exact(y,s)
    curves=p@w
    for k in [2,8,32]:
        np.testing.assert_allclose(utility(y,s,k).mean(0),u[:,k-1],atol=1e-13,rtol=0)
    d=u.max(0)-u[c['leaders'][1]].mean(0)
    c.update(f2_max_gap=d.max(),f2_loss=d.tolist(),auc_leaders=np.flatnonzero(c['auc']>=np.max(c['auc'])-1e-13).tolist())
    band,dist=simultaneous(curves,x.strata,seed,4096)
    z=g(dist); obs=g(u)
    c.update(bands=band,prompt_band95=np.quantile(np.abs(dist-u[None]).max(2),.95,axis=0).tolist(),
        growing=dict(growth=obs[-1]-obs[1],**percentile(z[:,-1]-z[:,1])))
    use=(y.sum(1)>=7)&(y.sum(1)<=25)
    if use.any():
        a=v[use];b=curves[use,:,7]
        assert np.isfinite(a).all()
        r=np.stack([a,b],axis=2)
        subset=dict(n=len(a),auc=a.mean(0).tolist(),eight=b.mean(0).tolist(),seed=seed+1)
        delta=g(r)
        rng=np.random.default_rng(seed+1)
        boot=delta[rng.integers(len(a),size=(4096,len(a)))].mean(1)
        for h,key in enumerate(['auc_delta','eight_delta']):
            subset[key]=dict(gap=delta[:,h].mean(),**percentile(boot[:,h]))
        c['stress']=subset
    else:c['stress']=dict(n=0)
    return c,curves

def evaluation(f,x,seed):
    c,curves=contrast_tests(x,seed)
    assert f['models']==c['models'] and c['models'][0]=='prm-7b'
    src=np.array([r['sign'] for r in f['source_pairs'].values()])
    signs=exact_signs(c)
    pred=np.array([r['gap'] for r in f['source_pairs'].values()])
    u=np.array(c['utility'])
    truth=np.stack([u[i]-u[j] for i,j in combinations(range(len(u)),2)])
    losses=u.max(0)-u[0]
    c['evaluation']=dict(misses=int((src[:,1:]!=signs[:,1:]).sum()),tests=signs[:,1:].size,
        average_error=np.abs(truth[:,1:]-pred[:,1:]).mean(),loss=losses.tolist(),worst=losses.max(),
        hit_all=bool(losses.max()<1e-13),growth_hit=bool(c['growing']['growth']>0) if f['gap_growth'] else None,
        reversals_beyond_band=sum(r['weakest_reversal']>c['bands']['ci9875'] for r in c['pairs']))
    return c,curves

def run(task,base):
    f=forecast()['targets'][task];s=f['seed']
    x=read(task,base)
    out=dict(task=task,job=os.environ['SLURM_JOB_ID'],lock=sha(LOCK),code=sha(Path(__file__)),origin=f,roles={})
    if task.startswith('llama'):
        other=read(task+'_source',base)
        assert other.models==x.models and np.array_equal(other.strata,x.strata)
        assert base['panels'][task]['meta']['id_sha']==base['panels'][task+'_source']['meta']['id_sha']
    for i,(role,mask) in enumerate(masks(task,x)):
        seed=s+100*i
        obj=x.subset(mask)
        record,curves=evaluation(f,obj,seed)
        if task.startswith('llama'):
            original,z=contrast_tests(other.subset(mask),seed)
            changes=curves-z
            band,dist=simultaneous(changes,obj.strata,seed,4096)
            paired=dict(mean=changes.mean(0).tolist(),gap_change=g(changes).mean(0).tolist(),band=band,
                endpoints={k:percentile(g(dist)[:,k-1]) for k in [2,8,32]})
            record['paired']=paired;record['source']=original
        out['roles'][role]=record
        if role==('all' if task.startswith('h') else 'deployment'):
            print(task,record['counts'],record['evaluation']['worst'],record['growing'],record['stress'],flush=True)
    return out

if __name__=='__main__':
    base,_=source()
    for task in sys.argv[1:]:
        save(Path(os.environ['RANK_PRIVATE'])/(task+'_curves.json'),run(task,base))
