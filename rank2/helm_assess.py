"""Paired NQ estimates on authenticated actions. One fitted decision per condition."""
import os,sys,json
import numpy as np
from rank2 import helm_fit as f,helm_panel as p,information
from rank2.helm_controls import flags
from rank2.helm_lexical import diagnostics
from rank2.expansion_assess import uniform_curves
from rank2.identity_aux import compare
from rank2.mt_eval import group_weights,Calibrator,choose
from rank2.menu import historical
from rank2.helm_panel import REWARDS,DIRECT,SUITES,METRIC
from rank2.helm_fit import grade,winners,BASIS
from rank2.decision import save

SEED=2026123182
RESEED=2026123183
DRAWS=16384
REFIT=1024
TAGS=REWARDS+DIRECT

def weights(groups,linked=None,draws=DRAWS,seed=SEED):
    ids,ix=np.unique(groups if linked is None else linked,return_inverse=True)
    assert len(ids)>1
    draw=np.random.default_rng(seed).exponential(size=(draws,len(ids)))
    w=group_weights(groups)
    d=draw[:,ix]*w
    return w,d/d.sum(axis=1,keepdims=True)

def summary(v,d):
    assert np.isfinite(v).all() and np.isfinite(d).all()
    k=int(np.floor(.025*(len(d)+1)))-1
    assert k>=0
    j=len(d)-1-k
    cut=np.partition(d,[k,j],axis=0)[[k,j]]
    return [dict(point=float(100*x),lower=float(100*l),upper=float(100*h)) for x,l,h in zip(v,*cut)]

def columns(rows,w,d):
    names=list(rows);out={}
    for offset in range(0,len(names),72):
        batch=names[offset:offset+72]
        x=np.column_stack([rows[k] for k in batch])
        assert x.shape==(len(w),len(batch))
        out.update(zip(batch,summary(w@x,d@x)))
    return out

def subset(b,rows,keep,donor=False,draws=DRAWS):
    groups=b.groups[keep];depend=b.donors[keep] if donor else groups
    out=dict(n=len(groups),groups=len(set(groups)),independent=len(set(depend)))
    if out['independent']<2:return dict(**out,estimates=None)
    w,d=weights(groups,depend,draws)
    return dict(**out,estimates=columns({name:v[keep] for name,v in rows.items()},w,d))

def avg(cells,names):
    return np.mean([cells[t] for t in names],axis=0)

def level(curves):
    return {k:v[:,BASIS] for k,v in curves.items()}

def readout(y,act,include_random=True):
    order=act['order']
    scores=act['scores']
    curves={name:grade(y,idx) for name,idx in (act['fixed']|act['simple']).items()}
    curves['oracle']=np.maximum.accumulate(y[:,order],axis=1)
    for tag in TAGS:
        curves[tag+'_noblank']=grade(y,act['noblank'][tag])
        curves[tag+'_uniform']=uniform_curves(scores[tag][:,order],y[:,order])
    for name in ['','_uniform','_offset','_noblank']:
        curves['direct'+name]=avg(curves,[t+name for t in DIRECT])
    values=level(curves)
    misc={}
    if include_random:
        for tag,(rnd,forced) in act['random'].items():
            misc[tag+'_random4']=(y*rnd).sum(1)
            misc[tag+'_forced4']=(y*forced).sum(1)
        for name in ['_random4','_forced4']:
            misc['direct'+name]=avg(misc,[t+name for t in DIRECT])
    return curves,values,misc

def contrasts(cells):
    names=set.intersection(*(set(v) for v in cells.values()))
    rows={t:f.outcomes({k:v[t] for k,v in cells.items() if t in v}) for t in names}
    return rows,f.primary(rows['rm_P'],rows['direct'])

def selected(s,d):
    return {k+'_'+l:v for k,x in s.items() if k in d for l,v in x.items()}

def events(act,y):
    order=act['order']
    oracle=y[:,order[:4]].max(1)
    opportunity=y.max(1)-oracle
    result={}
    for tag,u in act['fixed'].items():
        s,a=grade(y,u[:,[3,-1]]).T
        swap=u[:,3]!=u[:,-1]
        x=act['scores'][tag]
        z=grade(x,u[:,[3,-1]])
        assert np.array_equal(swap,z[:,1]>z[:,0])
        terms=dict(switched=swap.astype(float),damage=s*(1-a),gain=(1-s)*a,
                   flat=swap*(a==s),opportunity=opportunity,found=a*(1-oracle),
                   fix=a*(1-s)*oracle,all_failed=1-oracle,
                   tied_S=((x[:,order[:4]]==z[:,0,None]).sum(1)>1).astype(float),
                   tied_A=((x==z[:,1,None]).sum(1)>1).astype(float))
        assert np.array_equal(terms['gain'],terms['found']+terms['fix'])
        assert np.array_equal(terms['switched'],terms['damage']+terms['gain']+terms['flat'])
        result[tag]=terms
    result['direct']={k:np.mean([result[t][k] for t in DIRECT],axis=0) for k in result[DIRECT[0]]}
    return result

def combine_groups(cells):
    keys=list(cells[DIRECT[0]])
    assert all(list(v)==keys for v in cells.values())
    return {k:np.mean([cells[t][k] for t in DIRECT],axis=0) for k in keys}

def lexical(a,b,act,draws=DRAWS):
    seq=act['ce']['order'];y=b.y['c']
    inv=np.argsort(seq)
    keep=np.logical_and.reduce([b.fits[x] for x in SUITES])
    cover=flags(b.answers['c'],b.passage['e']).support
    tests={};aux={}
    for tag in TAGS:
        q=b.scores['cq'][tag];e=b.scores['ce'][tag]
        tests[tag]=z=diagnostics(seq,q,e,cover,y)
        base=act['ce']['simple']
        extras=inv[np.stack([base[k][:,[3,-1]] for k in ['plurality','containment','supported_plurality']],axis=1)]
        rows=[information.row_terms(y[i,seq],q[i,seq],e[i,seq],cover[i,seq],4,ex[:,0],ex[:,1])
              for i,ex in enumerate(extras)]
        aux[tag]=t={k:np.array([r[k] for r in rows],float) for k in rows[0]}
        for k,l in [('interaction','interaction'),('d_lo','free_lo'),('d_hi','free_hi'),
                    ('opportunity','coverage'),('opportunity_delta',None)]:
            values=t[l] if l else t['new_e']-t['new_q']
            assert np.allclose(z[k],values,atol=1.e-10,rtol=0),(k,l)
    for items in [tests,aux]:
        items['direct']=combine_groups(items)
        items['P']=items[a['c']['rm']['P']]
    detail={}
    for key,mask in [('all',np.ones(len(y),bool)),('fitting',keep)]:
        data=selected(tests,tests)
        common=selected(aux,aux)
        # Give the extra diagnostics their own prefix to avoid shadowing lexical checks.
        data.update({'extra_'+k:v for k,v in common.items()})
        levels=subset(b,data,mask,draws=draws)
        detail[key]=levels
        if levels['independent']<2:continue
        w=group_weights(b.groups[mask])
        add={}
        for name,items in aux.items():
            numbers={k:z[mask] for k,z in items.items()}
            row=[dict(zip(numbers,r)) for r in zip(*numbers.values())]
            r=information.summarize(row,w)
            add[name]={k:r[k] for k in ('s_r','s_d','a_r','a_d','transfer','residual')}
            for kind in ('boost','free'):
                add[name][kind+'_attainable']=bool(information.attainable(r,r['s_e'],r['a_e'],kind,1.e-10))
                add[name][kind+'_protected']=information.protected_expansion(r,r['s_q'],kind)
        detail[key]['rates_in_fractions']=add
    return detail

def scope(b,acts,metric,draws):
    cells={};curves={};rows={};detail={}
    for k,act in acts.items():
        y=b.grades[k[0]][metric]
        v,u,misc=readout(y,act)
        cells[k]=u
        for name,z in u.items():
            h,s,a=z.T
            for method,x in [('H',h),('S',s),('A',a),('D',a-s),('S-H',s-h)]:
                rows[k+'/'+name+'/'+method]=x
        for name,x in misc.items():rows[k+'/random/'+name]=x
        if metric==METRIC:
            curves[k]={name:(100*b.w@x).tolist() for name,x in v.items()}
            for tag,terms in events(act,y).items():
                for term,x in terms.items():rows[k+'/events/'+tag+'/'+term]=x
            if k[1]!='q':
                support=flags(b.answers[k[0]],b.passage[k[1]]).support
                for name,idx in act['fixed'].items():
                    rows[k+'/support/'+name]=grade(support,idx)[:,-1]
                rows[k+'/support/any']=support.any(1)
                rows[k+'/support/fraction']=support.mean(1)
    values,main=contrasts(cells)
    src=selected(values,values)
    rows.update({'compare/'+n:v for n,v in src.items()})
    rows.update(main)
    w,d=weights(b.groups,draws=draws)
    out=columns(rows,w,d)
    side={**main,**selected(values,['rm_P','direct']+TAGS)}
    fitting=np.logical_and.reduce([b.fits[k] for k in SUITES])
    for origin in 'co':
        present=np.array([all(a.strip() for a in ans) for ans in b.answers[origin]])
        narrow={k:v for k,v in side.items() if ('_'+origin in k or k in main and origin=='c')}
        for key,mask in [('no_blank',present),('fit_blank',fitting&present)]:
            detail[origin+'_'+key]=subset(b,narrow,mask,draws=draws)
        if origin=='o':
            detail['full_request']=subset(b,narrow,b.full,draws=draws)
    detail['fit']=subset(b,side,fitting,draws=draws)
    detail['linked']=subset(b,side,np.ones(len(w),bool),donor=True,draws=draws)
    return dict(primary={k:out[k] for k in main},all=out,subsets=detail,curves=curves),main

def refit(a,b,observed,n=REFIT):
    rng=np.random.default_rng(RESEED)
    def perturb(side):
        groups,ix=np.unique(side.groups,return_inverse=True)
        mass=rng.exponential(size=(n,len(groups)))[:,ix]*side.w
        return mass/mass.sum(1,keepdims=True)
    train=perturb(a);test=perturb(b)
    mu=train@a.y['c']
    scores=np.column_stack([Calibrator(a.scores['cq'][tag],a.y['c']).optimize(train)[0] for tag in REWARDS])
    index=choose(scores)
    values=np.empty((n,len(observed)));ref=0
    counts=np.zeros(len(a.y['c'][0]),int)
    cache={}
    for i,(hist,j) in enumerate(zip(mu,index)):
        seq=np.argsort(-historical(hist,1)[0])
        counts[seq[0]]+=1
        # All slots determine priority when scores tie, so use the full order.
        key=tuple(seq.tolist())+(int(j),)
        if key not in cache:
            d=f.values(b,slice(None),seq,REWARDS[j])
            assert list(observed)==list(d)
            if len(cache)>100:cache.clear()
            cache[key]=np.column_stack(list(d.values()))
        values[i]=test[i]@cache[key]
    obs=b.w@np.column_stack(list(observed.values()))
    return dict(seed=RESEED,n=n,chosen=dict(zip(REWARDS,np.bincount(index,minlength=len(REWARDS)).tolist())),
                history_top=counts.tolist(),effects=dict(zip(observed,summary(obs,values))))

def gates(primary):
    def positive(k):return bool(primary[k]['lower']>0.)
    screening=positive('rm_S-A')
    wins=screening and positive('rm_S-H')
    info=positive('lm_interaction') and positive('lm_D_E')
    reverse=info and positive('lm_minus_D_Q')
    relevant=reverse and positive('lm_D_E-W')
    return dict(screening=screening,wins=wins,information=info,reversal=reverse,relevance=relevant)

def run(a,b,lock,draws=DRAWS,refits=REFIT):
    fs=lock['selection']
    assert b.grades is not None
    actions={k:f.action(a,b,fs[k[0]],k) for k in SUITES}
    compare(lock['actions'],{k:v['detail'] for k,v in actions.items()})
    input_info={k:dict(complete=int(v.sum()),rows=len(v)) for k,v in b.fits.items()}
    results={}
    for m in p.h.METRICS:
        results[m],tmp=scope(b,actions,m,draws)
        if m==METRIC:main=tmp
        print('computed',m,flush=True)
    effects=results[METRIC]['primary']
    signed={k:dict(history=z['gap']-effects[k]['point'],cv=z['crossfit']-effects[k]['point'])
            for k,z in lock['prediction'].items()}
    assert set(effects)==set(signed)
    return dict(seed=SEED,draws=draws,assessment=b.signature(),fits=input_info,
                forecast_error=signed,tests=gates(effects),metrics=results,
                refit=refit(a,b,main,refits),lexical=lexical(fs,b,actions,draws))

def main():
    assert __debug__
    a,b,digest,lock=p.assess()
    rec=run(a,b,lock)
    assert p.pins()==lock['pins'] and p.sha(p.LOCK)==digest
    out=dict(job=os.environ['SLURM_JOB_ID'],forecast=digest,pins=p.pins(),**rec)
    save(p.BASE/out['job']/'helm_assessment.json',out)
    print('PASS assessment',len(b.groups),rec['tests'])
if __name__=='__main__':main()
