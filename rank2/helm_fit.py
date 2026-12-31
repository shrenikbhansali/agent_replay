"""Historical NQ decisions. No numerical assessment grades used by this module."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from rank2.helm_panel import (history,Side,pins,DIRECT,REWARDS,SUITES,FAMILIES,LOCK,sig,BASE,sha)
from rank2.helm_controls import controls,flags,preclude
from rank2 import helm_lexical as lex
from rank2.expansion import winners,grade,token,random_control,rates
from rank2.mt_eval import Calibrator,choose,top,group_weights
from rank2.menu import historical,offsets
from rank2.rbench_encode import atomic

BASIS=[0,3,-1]
WEIGHTS={'rm':REWARDS,'direct':DIRECT}
def orders(y,groups):
    _,ix,size=np.unique(groups,return_inverse=True,return_counts=True)
    assert max(size)<=3 and np.isin(y,[0.,1.]).all()
    units=6//size[ix]
    mu=units@y.astype(np.int64)/int(units.sum())
    assert np.allclose(mu,group_weights(groups)@y,rtol=0,atol=1.e-12)
    order=np.argsort(-historical(mu,1)[0])
    return order,mu

def select(y,w,z,tags):
    assert tags==sorted(tags)
    pair=[];threshold=[];full=[]
    for tag in tags:
        x=z[tag]
        v,t=Calibrator(x,y).optimize(w[None,:])
        pair.append(float(v[0]));threshold.append(float(t[0]))
        full.append(float(w@(top(x)*y).sum(1)))
    return dict(tags=tags,agreement=pair,threshold=threshold,full=full,
                P=tags[int(choose(np.array(pair)))],F=tags[int(choose(np.array(full)))])

def fit(a,origin):
    y=a.y[origin]
    seq,mu=orders(y,a.groups)
    fields={fam:select(y,a.w,a.scores[origin+'q'],tags) for fam,tags in FAMILIES.items()}
    return dict(order=seq.tolist(),means=mu.tolist(),**fields)

def alternatives(a,b,f,k):
    s=b.scores[k];out={};scale={}
    for fam,tags in FAMILIES.items():
        ranks=sum(rankdata(s[tag],method='average',axis=1) for tag in tags)
        out[fam+'_Borda']=ranks
        for tag in tags:
            out[tag]=s[tag]
            out[tag+'_offset'],scale[tag]=offsets(a.scores[k][tag],s[tag],a.y[k[0]],a.w)
        for key in ('P','F'):
            tag=f[fam][key]
            out[fam+'_'+key]=out[tag]
        out[fam+'_O']=out[f[fam]['P']+'_offset']
    return out,scale

def action(a,b,f,k):
    order=np.asarray(f['order']);answers=b.answers[k[0]]
    passage=None if k[1]=='q' else b.passage[k[1]]
    scores,slopes=alternatives(a,b,f,k)
    fixed={t:winners(order,x) for t,x in scores.items()}
    simple=controls(answers,order,passage)
    noblank={t:preclude(answers,order,x) for t,x in b.scores[k].items()}
    random={t:random_control(order,x) for t,x in b.scores[k].items()}
    detail=dict(actions={t:token(x) for t,x in fixed.items()},
                baselines={t:token(x) for t,x in simple.items()},
                nonblank={t:token(x) for t,x in noblank.items()},
                random={t:[sig(m) for m in v] for t,v in random.items()},
                uniform_inputs={t:sig(x) for t,x in b.scores[k].items()},
                slopes=slopes,fit=sig(b.fits[k]))
    if passage is not None:
        support=flags(answers,passage).support
        detail.update(support=sig(support),paired={t:lex.fingerprints(order,b.scores[k[0]+'q'][t],
                         x,support) for t,x in b.scores[k].items()})
    return dict(order=order,scores=scores,fixed=fixed,simple=simple,noblank=noblank,
                random=random,detail=detail)

def outcomes(v):
    """v maps a condition to rows at widths 1, 4, and all. All values in [0,1]."""
    d={}
    for k,x in v.items():
        h,s,a=x.T
        d.update({k+'_H':h,k+'_S':s,k+'_A':a,k+'_D':a-s,k+'_S-H':s-h})
    for k in ['ce','cw','oe']:
        if k not in v:continue
        q=k[0]+'q'
        for j,name in enumerate(['H','S','A']):d[k+'-'+q+'_'+name]=v[k][:,j]-v[q][:,j]
        d[k+'-'+q+'_D']=d[k+'_D']-d[q+'_D']
        d[k+'_A-'+q+'_S']=d[k+'_A']-d[q+'_S']
        d[k+'_A-H']=d[k+'_A']-d[k+'_H']
        assert np.allclose(d[k+'-'+q+'_D'],d[k+'-'+q+'_A']-d[k+'-'+q+'_S'])
    if 'cw' in v:
        for name in ('A','S','D'):d['ce-cw_'+name]=d['ce_'+name]-d['cw_'+name]
    return d

def primary(r,d):
    """Main directional statistics. Positive means the prespecified direction."""
    return {'rm_S-A':-r['cq_D'],'rm_S-H':r['cq_S-H'],
            'lm_interaction':d['ce-cq_D'],'lm_D_E':d['ce_D'],
            'lm_minus_D_Q':-d['cq_D'],'lm_D_E-W':d['ce-cw_D']}

def values(a,indices,seq,p):
    y=a.y['c'][indices]
    def payoff(t,k):
        x=a.scores[k][t][indices]
        return grade(y,winners(seq,x)[:,BASIS])
    cells={}
    for t in DIRECT:
        cells[t]=outcomes({k:payoff(t,k) for k in ['cq','ce','cw']})
    rm=outcomes({'cq':payoff(p,'cq')})
    lm={k:np.mean([v[k] for v in cells.values()],axis=0) for k in cells[DIRECT[0]]}
    return primary(rm,lm)

def crossfit(a):
    salted=lambda x:hashlib.sha256(('rank2-forecast-0'+x).encode()).hexdigest()
    mapping={g:i%5 for i,g in enumerate(sorted(set(a.groups),key=salted))}
    fold=np.array([mapping[g] for g in a.groups])
    out={}
    for j in range(5):
        test=fold==j
        y=a.y['c'][~test];g=a.groups[~test]
        seq,_=orders(y,g)
        scores={t:x[~test] for t,x in a.scores['cq'].items()}
        p=select(y,group_weights(g),scores,REWARDS)['P']
        for k,v in values(a,test,seq,p).items():
            out.setdefault(k,np.full(len(fold),np.nan))[test]=v
    assert all(np.isfinite(z).all() for z in out.values())
    return out

def predict(a,b,fc):
    v=values(a,slice(None),np.asarray(fc['order']),fc['rm']['P'])
    cv=crossfit(a)
    n=len(set(b.groups))
    def stat(key,x):
        groups=rates(a.groups,x[:,None])[:,0]
        var=float(groups.var(ddof=1))
        se=100*np.sqrt(var/n)
        return dict(gap=100*float(a.w@x),crossfit=100*float(a.w@cv[key]),
                    positive=float(a.w@(x>1.e-10)),negative=float(a.w@(x< -1.e-10)),
                    discordance=float(a.w@(abs(x)>1.e-10)),mean_absolute=float(a.w@abs(x)),
                    variance=var,planned=n,mde80=float(se*(1.960+.842)),mde90=float(se*(1.960+1.282)))
    return {key:stat(key,x) for key,x in v.items()}

def forecast(a,b,source):
    assert a.grades is not None and b.grades is None
    fs={k:fit(a,k) for k in 'co'}
    rec={k:action(a,b,fs[k[0]],k)['detail'] for k in SUITES}
    return dict(sealed=True,pins=source,history=a.signature(),assessment=b.signature(),
                selection=fs,actions=rec,prediction=predict(a,b,fs['c']))

def main():
    assert __debug__ and not LOCK.exists()
    a,b,z=history()
    result=forecast(a,b,z)
    assert pins()==z
    job=os.environ['SLURM_JOB_ID']
    atomic(BASE/job/LOCK.name,dict(job=job,**result))
    print('PASS masked',len(b.groups),result['selection']['c']['rm']['P'])
if __name__=='__main__':main()
