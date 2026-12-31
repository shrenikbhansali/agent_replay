"""Separate secondary forecasts for NQ. The primary forecast stays untouched."""
from pathlib import Path
import os,sys,json
import numpy as np
from rank2 import helm_panel as p,helm_fit as f,helm_assess as h,round_fit as r,gap_game as lp
from rank2.acquire import sha,ROOT
from rank2.menu import offsets
from rank2.game_audit import certify
from rank2 import access_nq as access
from rank2.identity_aux import compare
from rank2.mt_eval import choose
from rank2.encode import sig
from rank2.decision import save

LOCK=ROOT/'prereg/rank2_round_nq_forecast.json'
FIELD=sorted(h.TAGS)
PLAN=ROOT/'prereg/rank2_round_nq.md'
TAGS={'rm':p.REWARDS,'all':FIELD}

def pins():
    loc=[p.LOCK,PLAN,ROOT/'prereg/rank2_access_nq.md',ROOT/'rank2/access_nq.py']+[ROOT/'rank2'/s for s in ('round_nq.py','round_fit.py','rounds.py',
        'rounds_study.md','gap_game.py','game_audit.py','balanced.py','identity_aux.py','encode.py')]
    return {str(k.relative_to(ROOT)):sha(k) for k in loc}

def conditions(a,side,primary):
    """Rows on one side, for fixed scores and offsets trained on history."""
    template={}
    for k in p.SUITES:
        fit=primary['selection'][k[0]]
        seq=np.asarray(fit['order'])
        x,_=f.alternatives(a,side,fit,k)
        for j in FIELD:
            for suffix in ['','_offset']:
                name=j+suffix
                ids=f.winners(seq,x[name])[:,f.BASIS]
                template.setdefault(name,{})[k]=f.grade(side.y[k[0]],ids)
                if side is not a:
                    assert primary['actions'][k]['actions'][name]==f.token(f.winners(seq,x[name]))
    for suffix in ['','_offset']:
        for fam,tags in p.FAMILIES.items():
            template[fam+suffix]={k:np.mean([template[j+suffix][k] for j in tags],axis=0) for k in p.SUITES}
        template['half'+suffix]={k:.5*(template['direct'+suffix][k]+template['rm'+suffix][k]) for k in p.SUITES}
    rates={j:f.outcomes(r) for j,r in template.items()}
    for j in FIELD+['rm','direct','half']:
        for k in ['ce-cq_D','ce-cw_D','oe-oq_D']:
            rates[j]['offset_delta_'+k]=rates[j+'_offset'][k]-rates[j][k]
    return {j+'/'+k:x for j,d in rates.items() for k,x in d.items()}

def side_scores(side,tags,seq):
    return np.stack([side.scores['cq'][j][:,seq] for j in tags],axis=2)

def game(a,b,primary,frozen=None,limit=12):
    assert b.grades is None
    fit=primary['selection']['c']
    seq=np.asarray(fit['order']);y=a.y['c'][:,seq]
    G=lp.setup(len(seq),4)[0]
    x=side_scores(a,FIELD,seq)
    bx=side_scores(b,FIELD,seq)
    offset=f.alternatives(a,b,fit,'cq')[0]
    alt=np.stack([offset[t+'_offset'][:,seq] for t in FIELD],axis=2)
    U=lp.exact(a.w,y,x,G)
    z=lp.solve(U,len(seq),limit=limit,log=True) if frozen is None else frozen
    cert,joint=lp.verify(U,z)
    compare(cert,z['certificate'])
    audit=certify(U,z)
    assert audit["joint_l1_bound"]<1.e-7 and audit["input_pair_residual"]<1.e-8
    u=int(choose(U.mean(0)))
    j=FIELD.index(fit['rm']['P'])
    meta=dict(tags=FIELD,order=seq.tolist(),historical_uniform=U.mean(0).tolist(),
              P=j,uniform=u,exact_check=audit,scores=sig(bx),offset=sig(alt),witness=z)
    return meta,(seq,bx,G,joint,alt)

def round_plan(a,b,primary,tags,starts=12,steps=30):
    assert b.grades is None and tags==sorted(tags)
    seq=np.asarray(primary['selection']['c']['order'])[:r.N]
    y=a.y['c'][:,seq];x=side_scores(a,tags,seq)
    bx=side_scores(b,tags,seq)
    z,m,rand=r.build(y,x,a.w,seq,starts=starts,steps=steps)
    j=z['field']['P']
    adj=offsets(x[:,:,j],bx[:,:,j],y,a.w)[0]
    meta=dict(tags=tags,history=z,actions=r.fixed(bx,z,m,seq),offset=sig(adj))
    return meta,(seq,bx,m,rand,adj)

def prediction(a,b,primary,src,frozen=None,starts=12,steps=30,limit=12):
    assert b.grades is None and primary['assessment']==b.signature()
    forms=conditions(a,a,primary)
    hist={k:float(100*a.w@x) for k,x in forms.items()}
    cases={k:round_plan(a,b,primary,tags,starts,steps) for k,tags in TAGS.items()}
    objective,data=game(a,b,primary,frozen,limit)
    allowing,fixed=access.plan(a,b,primary) if a.y['c'].shape[1]==31 else ({},{})
    table=dict(admission=allowing,sealed=True,assessment=b.signature(),pins=src,historical=hist,game=objective,
           exact={k:v[0] for k,v in cases.items()})
    return table,(data,{k:v[1] for k,v in cases.items()},fixed)

def intersection(rows,w,d):
    """Minimum of point estimates and separate lower bounds against each comparator."""
    x=np.column_stack(list(rows.values()))
    lower=int(.05*(len(d)+1))-1
    assert lower>=0
    lo=np.partition(d@x,lower,axis=0)[lower]
    avg=w@x
    return dict(point=float(100*min(avg)),lower=float(100*min(lo)),
                by_judge={j:dict(point=float(100*r),lower=float(100*s)) for j,r,s in zip(rows,avg,lo)})

def deployment(b,meta,inputs,w,d):
    seq,bx,G,joint,alt=inputs
    z=lp.witness(bx,b.y['c'][:,seq],G,joint,np.array(meta['witness']['pi']),
                 meta['P'],meta['uniform'],alt)
    ref={t:z['vs_raw'+str(j)] for j,t in enumerate(meta['tags'])}
    worst=intersection(ref,w,d)
    worst['lower_after_repair']=worst['lower']-100*meta['exact_check']['joint_l1_bound']
    return dict(worst=worst,all=h.columns(z,w,d))

def evaluate_rounds(b,meta,inputs,w,d):
    seq,bx,m,rand,adj=inputs
    fit=meta['history'];y=b.y['c'][:,seq]
    assert r.fixed(bx,fit,m,seq)==meta['actions']
    z,details=r.test_values(y,bx,w,fit,m,rand,adj)
    g=r.rounds.menus(4)
    def bank(name):
        return r.payoff(y,bx,g[m[name]])[0].mean(2,dtype=float)
    a,c=map(bank,fit['match']['names'])
    i,j=fit['match']['judges']
    assert np.allclose(z['matched'],(a[:,i]+c[:,j])/2)
    ref={t:z['matched']-(a[:,v]+c[:,v])/2 for v,t in enumerate(meta['tags'])}
    worst=intersection(ref,w,d)
    assert worst['point']<=50*w@z['match-crossed']+1.e-8
    return dict(worst=worst,details=details,all=h.columns(z,w,d))

def result(a,b,primary,meta,inputs,draws=h.DRAWS):
    w,d=h.weights(b.groups,draws=draws)
    data,cases,fixed=inputs
    forms=conditions(a,b,primary)
    donor=h.subset(b,{k:v for k,v in forms.items() if 'cw' in k},
                   np.ones(len(b.index),bool),True,draws)
    more=access.readout(b,meta['admission'],fixed,w,d,intersection) if fixed else {}
    return dict(admission=more,seed=h.SEED,draws=draws,assessment=b.signature(),
                game=deployment(b,meta['game'],data,w,d),
                exact={k:evaluate_rounds(b,meta['exact'][k],t,w,d) for k,t in cases.items()},
                information=h.columns(forms,w,d),donors=donor)

def main(mode):
    assert __debug__ and mode in ('lock','assess') and LOCK.exists()==(mode=='assess')
    src=pins()
    primary=json.loads(p.LOCK.read_text());primary.pop('job')
    a,b,source=p.history()
    compare(primary,f.forecast(a,b,source))
    job=os.environ['SLURM_JOB_ID'];dest=Path(os.environ['RANK_PRIVATE'])
    if mode=='lock':
        rec,_=prediction(a,b,primary,src)
        assert pins()==src and source==p.pins() and rec['assessment']['grades'] is None
        save(dest/LOCK.name,dict(job=job,**rec))
        print('PASS locked',len(rec['historical']),rec['game']['witness']['tight'])
        return
    digest=sha(LOCK)
    rec=json.loads(LOCK.read_text());rec.pop('job')
    table,inputs=prediction(a,b,primary,src,rec['game']['witness'])
    compare(rec,table)
    assert sha(LOCK)==digest and pins()==src and source==p.pins()
    p._open(b,False,src[str(p.LOCK.relative_to(ROOT))])
    out=result(a,b,primary,rec,inputs)
    assert sha(LOCK)==digest and pins()==src and source==p.pins()
    save(dest/'round_nq_assessment.json',dict(job=job,lock=digest,**out))
    print('PASS assessment',len(out['information']),out['game']['worst']['point'])

def test():
    from rank2.test_helm_pipeline import generate
    rng=np.random.default_rng(87140)
    a=generate(rng,30,16,'A');b=generate(rng,42,16,'B')
    y=b.grades;b.grades=None
    primary=f.forecast(a,b,{})
    lock,private=prediction(a,b,primary,{},None,2,3,2)
    rec=json.loads(json.dumps(lock))
    table,inputs=prediction(a,b,primary,{},rec['game']['witness'],2,3,2)
    compare(rec,table)
    b.grades=y
    out=result(a,b,primary,table,inputs,draws=85)
    assert set(lock['historical'])==set(out['information'])
    json.dumps(out,allow_nan=False)
    a=generate(rng,40,31,'A');b=generate(rng,45,31,'B')
    y=b.grades;b.grades=None
    lock=f.forecast(a,b,{})
    rec,act=access.plan(a,b,lock)
    b.grades=y
    views=access.readout(b,rec,act,*h.weights(b.groups,draws=86),intersection)
    assert len(views)==5 and len(rec['restricted'])==10
    json.dumps(views,allow_nan=False)
    print('PASS secondary synthetic',len(out['information']))
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:main(sys.argv[1])
