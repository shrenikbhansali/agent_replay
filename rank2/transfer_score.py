"""Score all prespecified source and pilot transfer forecasts; simultaneous bands."""
import os,sys,json
from pathlib import Path
from math import comb
from itertools import combinations
import numpy as np
from rank2.transfer import LOCK,SRC,ROOT,MIX,PAIR,seed,sha,TASKS,load,save
from rank2.trajectory import exact

def winners(u):
    return [np.flatnonzero(v>=v.max()-1e-13).tolist() for v in u.T]

def exact_signs(z):
    rows=np.array(z['exact_num'],object)
    rows=np.array([[int(v) for v in r] for r in rows],object)
    t=rows.shape[1]
    w=np.array([[comb(t-1-i,k) for k in range(t)] for i in range(t)],object)
    num=rows@w
    return np.stack([np.sign(num[i]-num[j]) for i,j in combinations(range(len(rows)),2)]).astype(int)

def simultaneous(curves,strata,seed,reps):
    # Same random stream as the first 95% audit, now with 4-task error allocation.
    n,j,t=curves.shape
    rng=np.random.default_rng(seed)
    u=curves.mean(0)
    out=[]
    for begin in range(0,reps,128):
        counts=np.zeros((min(reps-begin,128),n))
        for s in np.unique(strata):
            sel=strata==s
            m=int(sel.sum())
            counts[:,sel]=rng.multinomial(m,np.full(m,1/m),len(counts))
        z=(counts@curves.reshape(n,-1)/n).reshape(len(counts),j,t)
        out.append(z)
    dist=np.concatenate(out)
    peak=np.ptp(dist-u,axis=1)[:,1:].max(1)
    return dict(reps=reps,seed=seed,ci95=float(np.quantile(peak,.95)),ci9875=float(np.quantile(peak,.9875))),dist

def scores(q,u,top,w,signs,truth,dist):
    t=u.shape[1]
    losses=w.max(0)-np.stack([w[r,i].mean() for i,r in enumerate(top)])
    sign_e=signs[:,1:]!=truth[:,1:]
    out=dict(auc=np.flatnonzero(q>=q.max()-1.e-13).tolist(),mae=np.abs(u[:,1:]-w[:,1:]).mean(),
        rmse=float(np.sqrt(np.square(u[:,1:]-w[:,1:]).mean())),lost=losses[1:].tolist(),
        all=sign_e.size,errors=int(sign_e.sum()),leader_hits=int((losses[1:]<1.e-13).sum()),results={})
    for k in sorted(set([2,8,16,32,t])):
        result={}
        for key,r in [('auc',out['auc']),('two',top[1]),('at_k',top[k-1])]:
            regret=w[:,k-1].max()-w[r,k-1].mean()
            test=dist[:,:,k-1]
            dev=test.max(1)-test[:,r].mean(1)
            result[key]=dict(chosen=r,hit=bool(regret<1.e-13),loss=regret,
                boot95=np.quantile(dev,[.025,.975]).tolist())
        out['results'][k]=result
    return out

def audit(task):
    path=ROOT/f'rank2/evidence/transfer/{task}_transfer.json'
    z=json.loads(path.read_text());c=z['curve']
    assert task in TASKS and sha(LOCK)==z['lock']
    x=load(task,'deployment').cached()
    assert x.fingerprint()==z['target']['sha256']
    profiles,_,_,_,_,prob=exact(x.y,x.s)
    u=profiles@prob
    w=np.array(c['utility'])
    np.testing.assert_allclose(u.mean(0),w,atol=1e-13,rtol=0)
    band,dist=simultaneous(u,x.strata,seed(task)+20010,4096)
    assert abs(band['ci95']-c['bootstrap']['uniform95'])<=1e-12
    pairs=[p for p in c['pairs'] if p['low']< -band['ci9875'] and p['high']>band['ci9875']]
    truth=exact_signs(c)
    src=json.loads(SRC.read_text())['sources'][z['source']]
    pilot=json.loads(LOCK.read_text())['targets'][task]
    selection=dict(z['selection_curve'],auc=z['selection_auc'])
    estimates=dict(source=src,pilot=pilot['curve'],
        shrunk=dict(utility=pilot['shrunk_utility'],auc=pilot['shrunk_auc']),selection=selection)
    evaluation={}
    for origin,v in estimates.items():
        pred=np.array(v['utility'])
        top=winners(pred)
        if origin=='source':
            assert top==v['exact_maxima']
            signs=np.array(list(v['signs'].values()))
        elif origin=='shrunk':
            adv=np.stack([pred[i]-pred[j] for i,j in combinations(range(len(pred)),2)])
            signs=np.where(np.abs(adv)<=1e-13,0,np.sign(adv))
        else:
            signs=exact_signs(v)
            assert top==v['leaders']
        evaluation[origin]=scores(np.array(v['auc']),pred,top,w,signs,truth,dist)
    base=z['results']['96'];p=pilot['results']['96']
    gain=base['primary']['gain'];forecast=p['primary']['gain']
    gain_eval=dict(gain=gain,pilot=forecast,pilot_error=abs(gain-forecast),zero_error=abs(gain),
             source_sign_correct=bool((gain>0)==(z['source']=='college_math')),
             pilot_sign_correct=bool((gain>0)==(forecast>0)),predictions={})
    for key in base['methods']:
        actual=base['methods'][key];pred=p['methods'][key]
        d=dict(choice_TV=float(.5*np.abs(np.array(actual['freq'])-pred['freq']).sum()))
        for m in ['regret','switch','disagree','utility','spent','completed']:
            d[m]=dict(actual=actual[m],forecast=pred[m],error=abs(actual[m]-pred[m]))
        gain_eval['predictions'][key]=d
    return dict(task=task,job=os.environ['SLURM_JOB_ID'],lock=sha(LOCK),main=sha(path),
                bands=band,certified_reversals=pairs,maximal_loss=c['f2_maximum_loss'],
                worst_k=c['f2_worst_k'] if c['f2_maximum_loss']>0 else None,
                counts=c['counts'],forecasts=evaluation,intervention=gain_eval)

if __name__=='__main__':
    for task in sys.argv[1:]:
        rec=audit(task)
        save(Path(os.environ['RANK_PRIVATE'])/f'{task}_forecast_score.json',rec)
        print(task,rec['bands'],len(rec['certified_reversals']),flush=True)
