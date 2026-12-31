"""Fit translation decision rules on selection documents only. No assessment vectors."""
from collections import defaultdict
from pathlib import Path
import os,json,sys
import numpy as np
from rank2.mt_data import samples,metadata,PLAN,ENROLL,ROOT,sha
from rank2.mt_eval import Evaluation,group_weights,normalize,pool,choose
from rank2.decision import save

RISK=ROOT/'prereg/rank2_mt_risk.md'
VARIANTS=['main','segment','noblank','nospeech','trim','organizers','first','second']
DRAWS=1024
SEED=2026123102

def code():
    return {f:sha(ROOT/'rank2'/f) for f in ['mt_eval.py','mt_data.py','mt_select.py','mt_enroll.py']}

def adjust(d,variant,part):
    if variant in ('trim','organizers','first','second') and d.year!='wmt25':return None
    if variant in ('first','second') and d.unit!='esa':return None
    rater={'first':1,'second':2}.get(variant,0)
    if part=='assess' and rater:rater=3-rater
    if variant=='noblank':d=d.restriction(~d.blank)
    if variant=='nospeech':d=d.restriction(d.domains!='speech')
    w=group_weights(d.groups)
    if variant=='segment':w=np.full(len(d.indices),1/len(d.indices))
    return d,rater,w

def group_by(data):
    out=defaultdict(list)
    for key,d in data.items():out[d.year,d.unit].append(key)
    return list(out.values())

def weights(data,num,seed):
    names=np.unique(np.concatenate([d.groups for d in data.values()]))
    draw=np.random.default_rng(seed).exponential(size=(num,len(names)))
    return names,draw

def centered(x):
    return x-x.mean(-1,keepdims=True)

def shrink(data,ev,keys):
    """Estimate squared-error shrinkage to peers, with shared group influences."""
    allg=np.unique(np.concatenate([data[k].groups for k in keys]))
    X=[];H=[]
    for k in keys:
        g,ix,c=np.unique(data[k].groups,return_inverse=True,return_counts=True)
        j=ev[k].f.shape[2];m=len(g)
        v=ev[k].f[:,-1]
        z=np.zeros((m,j))
        np.add.at(z,ix,centered(v))
        z/=c[:,None]
        x=z.mean(0);X.append(x)
        h=np.zeros((len(allg),j))
        h[np.searchsorted(allg,g)]=(z-x)/np.sqrt(m*(m-1))
        H.append(h)
    X,H=np.stack(X),np.stack(H)
    def loo(v):return (v.sum(0)-v)/(len(v)-1)
    A=loo(X);V=float((H*H).sum());C=float((H*loo(H)).sum());den=float(((X-A)**2).sum())
    w=max(0.,min(1.,1-(V-C)/den)) if den>1e-20 else 0.
    return dict(weight=w,V=V,C=C,denominator=den),dict(zip(keys,(1-w)*A+w*X))

def metrics(z):
    res={}
    for key in z:
        r=z[key]
        a=int(choose(r)[0])
        res[key]=dict(score=r[0].tolist(),choice=a,tied=np.flatnonzero(r[0]>=r[0].max()-1e-12).tolist())
    return res

def contrast(x,a,b):
    idx=np.arange(len(x))
    return x[idx,a]-x[idx,b]

def summarize(d,e,w,eps,rater,z):
    h=e.y;n,t,j=d.scores.shape
    assert d.models==sorted(d.models)
    z['Comet']=np.array([[float(m in ['CometKiwi','COMETKiwi22']) for m in d.models]])
    assert z['Comet'].sum()==1
    res=dict(year=d.year,lp=d.lp,part=d.part,unit=d.unit,variant=d.variant,
        fingerprint=d.fingerprint(),raters=len(d.humans),rater=rater,models=d.models,
        systems=d.systems,documents=len(np.unique(d.groups)),n=n,t=t,j=j,
        costs=dict(slots=n*t,calls=n*t*j,union=int((e.top>0).any(2).sum()),support=int(e.query.sum()),
                   needed_rows=int(e.query.any(1).sum()),human=(1 if rater else len(d.humans))*n*t),
        choices=metrics(z),system_choice=int(choose(w@h)),threshold=eps.tolist(),
        curves=np.einsum('i,ikj->jk',w,e.f).tolist())
    assert np.allclose(np.array(res['curves'])[:,-1],res['choices']['Full']['score'])
    assert res['costs']['support']<=res['costs']['union']<=n*t
    return res

def forecasts(keys,data,ev,F,H,assessment,coef,blend):
    # F includes the unperturbed value in position zero, then the bootstrap draws.
    p=np.stack([centered(F[k]['Pair'][0]) for k in keys])
    u=np.stack([centered(F[k]['Full'][0]) for k in keys])
    out={};mde=[]
    for i,k in enumerate(keys):
        z=F[k];v=z['Full'];s=z['Pair']
        a=choose(v);b=choose(s);l,r=int(a[0]),int(b[0])
        J=len(v[0]);mask=np.arange(len(keys))!=i
        slope=max(0.,float((p[mask]*u[mask]).sum()/max((p[mask]**2).sum(),1.e-20)))
        dx=contrast(v,a,b);fresh=v[0,a]-v[0,b]
        vector=dict(Zero=np.zeros(J),Raw=v[0],Leave=z['FullLoo'][0],Half=z['FullHalf'][0],
                    Eight=z['Eight'][0],Margin=slope*s[0],Shrink=blend[k])
        pred={j:float(x[l]-x[r]) for j,x in vector.items()}
        pred['Refit']=float(fresh[1:].mean()) if l!=r else 0.
        pred['Correct']=float(dx[0]-(dx[1:]-fresh[1:]).mean()) if l!=r else 0.
        fixed=v[1:,l]-v[1:,r]
        scale=(H[k]['documents']/assessment[k]['components'])**.5
        mde.append(fixed*scale)
        # Row names and per-row judgments stay private. Only selection frequencies leave scratch.
        out[k]=dict(weight=coef['weight'],slope=slope,gain=pred,
             centered={name:centered(vec).tolist() for name,vec in vector.items()},
             accuracy=dict(reselected_gain=float(fresh[1:].mean()),
                disagreement=float((a[1:]!=b[1:]).mean()),
                pair_switch=float((b[1:]!=r).mean()),full_switch=float((a[1:]!=l).mean()),
                fixed_sd=float(fixed.std(ddof=1)),projected_sd=float(fixed.std(ddof=1)*scale),
                full_frequency=(np.bincount(a[1:],minlength=J)/DRAWS).tolist(),
                pair_frequency=(np.bincount(b[1:],minlength=J)/DRAWS).tolist()))
    return out,dict(zip(keys,mde))

def selection(data,variant,sim,assessment):
    res={};F={};ev={};held={};boot=variant=='main'
    if boot:allg,draw=sim
    filtered={}
    for k,v in data.items():
        t=adjust(v,variant,'select')
        if t is None:continue
        d,rater,w=t;filtered[k]=d
        e=ev[k]=Evaluation(d.scores,d.grade(rater))
        fit=w[None]
        if boot:
            sel=np.searchsorted(allg,d.groups)
            fit=np.vstack([fit,normalize(w[None]*draw[:,sel])])
        z,eps=e.fit(fit);F[k]=z
        held[k]=(w,eps[0],rater)
    cov={};power={};bank={}
    for keys in group_by(filtered):
        pool([F[k] for k in keys])
        d=filtered[keys[0]]
        if boot:
            coeff,U=shrink(filtered,ev,keys)
            cov[d.year+'-'+d.unit]=coeff
        for k in keys:
            z=F[k]
            if boot:
                z['Shrink']=U[k][None]
                bank[k]=np.column_stack([choose(z[name][1:]) for name in ['Full','Pair','Two','Eight','RRP']])
            res[k]=summarize(filtered[k],ev[k],*held[k],z)
            res[k]['variant']=variant
        if boot:
            forecasts_by,pow_by=forecasts(keys,filtered,ev,F,res,assessment,coeff,U)
            for k in keys:res[k]['forecast']=forecasts_by[k]
            power.update(pow_by)
    if boot:
        for unit in ['esa','mqm']:
            ids=[k for k,d in filtered.items() if d.unit==unit]
            if not ids:continue
            cov['mde_'+unit]=float(np.mean([power[k] for k in ids],0).std(ddof=1)*2.8)
    return res,cov,bank

def run():
    meta=metadata()
    base={d.key:d for d in samples('select',meta=meta)}
    assess={k:v['assess'] for k,v in json.loads(ENROLL.read_text())['panels'].items() if 'assess' in v}
    assert len(base)==28 and set(base)==set(assess)
    assert all(v.part=='select' for v in base.values())
    sim=weights(base,DRAWS,SEED)
    path=Path(os.environ['RANK_PRIVATE'])
    out=dict(job=os.environ['SLURM_JOB_ID'],plan=sha(PLAN),risk=sha(RISK),enroll=sha(ENROLL),
        code=code(),stage='select',sealed=True,seed=SEED,draws=DRAWS,variants={})
    for variant in VARIANTS:
        if variant in ['trim','organizers']:
            data={d.key:d for d in samples('select',variant,meta=meta) if d.year=='wmt25'}
        else:data=base
        res,cov,bank=selection(data,variant,sim,assess)
        if variant=='main':
            out.update(panels=res,covariance=cov)
            np.savez_compressed(path/'refits.npz',**bank)
            out['refits']=sha(path/'refits.npz')
            for unit in ['esa','mqm']:
                arr=[x for x in res.values() if x['unit']==unit]
                assert len(arr)==(23 if unit=='esa' else 5)
                print(unit,'mde',cov['mde_'+unit], 'count changed',sum(
                    a['choices']['Full']['choice']!=a['choices']['Pair']['choice'] for a in arr))
                print('predictions',{m:np.mean([a['forecast']['gain'][m] for a in arr])
                         for m in arr[0]['forecast']['gain']})
                print('reads',sum(a['costs']['support'] for a in arr),sum(a['costs']['slots'] for a in arr))
            save(path/'selection_main.json',out)
        else:out['variants'][variant]=res
        print('finished',variant,len(res),flush=True)
    save(path/'rank2_mt_decisions.json',out)
if __name__=='__main__':run()
