"""Conditional assessment of historical grounding decisions. No scoring calls."""
import os,json
from pathlib import Path
import numpy as np
from rank2 import ground_fit as f,ground_panel as p,ground_triples as tr
from rank2.helm_assess import columns,weights
from rank2.identity_aux import compare
from rank2.acquire import sha
from rank2.expansion import token,grade
from rank2.decision import save

def summarize(b,rows,draws,linked=False):
    unit=b.donors if linked else b.groups
    size=len(set(unit))
    out=dict(n=len(unit),units=size,linked=linked)
    if size<2:
        return dict(**out,stats={k:dict(point=float(100*b.w@v)) for k,v in rows.items()} if size else None)
    w,d=weights(b.groups,unit,draws,f.SEED)
    assert np.allclose(w,b.w)
    return dict(**out,stats=columns(rows,w,d))

def utilities(b,rec,acts,metric):
    seq=np.array(rec['fit']['order']);y=b.grades[metric]
    tables={k:f.payoffs(y,v,rec['fit'],seq) for k,v in acts.items()}
    names=f.contrasts(tables)
    rows={t+'/'+k:v for t,r in names.items() for k,v in r.items()}
    for k,z in tables.items():
        for t,c in z.items():
            for i in [2,4]:rows[t+'/'+k+'_width'+str(i+1)]=c[:,i]
    for tag in f.TAGS+['rm','direct','P']:
        for contrast in ['e-q_D','e-w_D','e_D','q_D','w_D']:
            rows[tag+'/offset_delta_'+contrast]=rows[tag+'_offset/'+contrast]-rows[tag+'/'+contrast]
    return rows

def shifts(b,rec,acts):
    flags=b.indicators
    q=flags['accepted_abstention'].any(1)
    out={}
    for t in f.TAGS:
        def diff(a,ia,c,ic):
            u=acts[a][t][:,ia];v=acts[c][t][:,ic]
            def d(z):
                i=np.arange(len(z));return z[i,u].astype(float)-z[i,v].astype(float)
            delta=d(b.y)
            return dict(change=(u!=v).astype(float),gain=np.maximum(delta,0),
                        loss=np.maximum(-delta,0),net=delta,
                        has_accepted_abstention=delta*q,other=delta*(~q),
                        **{key:d(flags[key]) for key in ('abstention','incorrect_refusal','truncated','has_span','length')})
        z={}
        for k in p.SUITES:
            z[k+'_D']=diff(k,5,k,3)
            z[k+'_D2']=diff(k,5,k,1)
        for k in ['q','w']:
            for i,col in [(3,'S'),(5,'A')]:z['e-'+k+'_'+col]=diff('e',i,k,i)
        out[t]={name+'_'+metric:x for name,vals in z.items() for metric,x in vals.items()}
    for head,tags in p.FAMILIES.items():
        out[head]={k:np.mean([out[t][k] for t in tags],axis=0) for k in out[tags[0]]}
    out['P']=out[rec['fit']['selection']['P']]
    # columns() scales by 100. Retain ordinary characters for length units.
    return {t+'/'+k:v/(100 if k.endswith('_length') else 1) for t,z in out.items() for k,v in z.items()}

def focus(rows):
    return {k:x for k,x in rows.items() if k.split('/')[0] in
            ['P','rm','direct','direct_offset','P_offset','oracle',*p.DIRECT]}

def check(b,rec,act):
    assert b.y is not None and len(set(b.groups))==rec['assess_groups']
    for k,vals in act.items():
        assert {t:token(v) for t,v in vals.items()}==rec['plans'][k]['actions']
        for v in vals.values():assert v.shape==b.y.shape

def compact(b,rec,act,draws):
    check(b,rec,act)
    rows=focus(utilities(b,rec,act,p.METRIC))
    return dict(audit=b.audit(),primary=summarize(b,rows,draws))

def main_readout(b,rec,actions,draws):
    act,trip=actions
    check(b,rec,act)
    primary=utilities(b,rec,act,p.METRIC)
    movement=shifts(b,rec,act)
    for t in f.TAGS+['direct','rm','P']:
        for k in p.SUITES:
            u=t+'/'+k+'_D'
            assert np.allclose(primary[u],movement[u+'_net'])
            assert np.allclose(primary[u],movement[u+'_gain']-movement[u+'_loss'])
            assert np.allclose(primary[u],movement[u+'_has_accepted_abstention']+movement[u+'_other'])
    tstats={};meta={}
    for k,arms in trip.items():
        for field,idx in arms.items():
            spec=rec['triples'][k][field]
            z,extra=tr.readout(b,idx,spec)
            meta[k+'/'+field]=extra
            tstats.update({k+'/'+field+'/'+m:v for m,v in z.items()})
    base=summarize(b,{**{'triple/'+k:v for k,v in tstats.items()},**primary,
                      **{'moves/'+k:v for k,v in movement.items()}},draws)
    linked=summarize(b,{**focus(primary),**{'triple/'+k:v for k,v in tstats.items() if k.startswith('w/')}},draws,True)
    variants={metric:summarize(b,focus(utilities(b,rec,act,metric)),draws)
              for metric in p.METRICS if metric!=p.METRIC}
    subsets={}
    for k,keep in [('official',b.official_test),('fit',np.stack(list(b.fits.values())).all(0)),
                   ('any_accepted_abstention',b.indicators['accepted_abstention'].any(1)),
                   ('no_accepted_abstention',~b.indicators['accepted_abstention'].any(1))]:
        if np.all(keep):subsets[k]=dict(same_as_main=True)
        elif not keep.any():subsets[k]=dict(n=0)
        else:subsets[k]=summarize(b.subset(keep),{name:x[keep] for name,x in focus(primary).items()},draws)
    return dict(primary=base,linked=linked,variants=variants,subsets=subsets,audit=b.audit(),triples=meta)

def run(a,b,seal,actions,draws=f.DRAWS):
    assert b.y is not None
    main=main_readout(b,seal['main'],actions['main'],draws)
    test=p.official_subset(a,b,'assessment_test')
    historical=compact(test,seal['official'],actions['official'][0],draws)
    otrain=p.official_subset(a,b,'official_train')
    otest=p.official_subset(a,b,'official_test')
    assert not set(otrain.donors)&set(otest.donors)
    refit,act=f.recommend(otrain,otest,False)
    full=compact(otest,refit,act[0],draws)
    return dict(seed=f.SEED,draws=draws,main=main,official=historical,
                full_official=dict(results=full,fit=refit['fit'],plans=refit['plans']),
                assessed=b.signature())

def main():
    assert __debug__
    digest=sha(p.LOCK);rec=json.loads(p.LOCK.read_text());rec.pop('job')
    a,b,z=p.history()
    replay,actions=f.forecast(a,b,z)
    compare(rec,replay)
    assert sha(p.LOCK)==digest and z==p.pins()
    p._open(b,False,digest)
    out=run(a,b,rec,actions)
    assert sha(p.LOCK)==digest and z==p.pins()
    save(Path(os.environ['RANK_PRIVATE'])/'ground_assessment.json',
         dict(job=os.environ['SLURM_JOB_ID'],lock=digest,**out))
    print('PASS grounding',out['main']['primary']['n'],len(out['main']['primary']['stats']))
if __name__=='__main__':main()
