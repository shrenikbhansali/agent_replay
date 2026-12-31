"""Locked nested menus on the seven additional tasks and development diagnostics."""
from dataclasses import replace
from pathlib import Path
import sys,os,json
import numpy as np
from rank2.expansion import (order,grade,forecast,random_control,winners,order_digest,token,
    primary,share,proof,pins,obtain,aux_grades,top,ROOT,DIR,SOURCES,read,LOCK,TARGET,SEED,
    DRAWS,SEAL,AUX,PRIMARY,EXPOSED,CLEAN,ACTIONS,METHODS,BASIS,GAPS,Shared,sha,save)
from rank2.mt_inference import Resampling
from rank2.identity_assess import strata,info
from rank2.identity_aux import Extended,read_tables,compare,restrict

def uniform_curves(x,y):
    win=np.maximum.accumulate(x,axis=1)
    total=y[:,0].copy();count=np.ones(len(x))
    out=y.copy()
    for j in range(1,x.shape[1]):
        best=x[:,j]==win[:,j];improve=x[:,j]>win[:,j-1]
        total=total*(~improve)+best*y[:,j]
        count=count*(~improve)+best
        out[:,j]=total/count
    assert abs(out[:,-1]-np.sum(top(x)*y,axis=1)).max()<1.e-10
    return out

def profile(y,w,u,seq,score):
    n,t=y.shape
    assert u.shape==(n,t)
    x=score[:,seq]
    assert np.array_equal(grade(score,u),np.maximum.accumulate(x,axis=1))
    changed=u[:,1:]!=u[:,:-1]
    assert np.array_equal(changed,x[:,1:]>np.maximum.accumulate(x[:,:-1],axis=1))
    z=grade(y,u)
    s=share(u,w,t)
    mx=np.maximum.accumulate(y[:,seq],axis=1)
    assert (z<=mx).all()
    # Net loss is the sum of marginal changes from all later records.
    inc=np.diff(z,axis=1)
    assert np.allclose(inc[:,3:].sum(1),z[:,-1]-z[:,3])
    assert not np.any((inc!=0)&~changed)
    swap=u[:,3]!=u[:,-1]
    diff=z[:,3]-z[:,-1]
    assert np.array_equal(swap,grade(score,u)[:,-1]>grade(score,u)[:,3])
    oracle_change=mx[:,-1]-mx[:,3]
    diffs=dict(switch=swap,win=diff>0,loss=diff<0,flat=swap&(diff==0),points_lost=np.maximum(diff,0),
               points_gained=np.maximum(-diff,0),headroom=oracle_change,
               all_failed=mx[:,3]==0,found=(mx[:,3]==0)&(z[:,-1]>0),
               original_possible=mx[:,3]>0,net_if_possible=diff*(mx[:,3]>0))
    means={k:float(w@v) for k,v in diffs.items()}
    assert abs(means['switch']-means['win']-means['loss']-means['flat'])<1.e-10
    assert abs(w@diff-means['points_lost']+means['points_gained'])<1.e-10
    def ratio(x,z):return float(x/z) if z>1.e-10 else None
    means.update(damage_given_change=ratio(means['win'],means['switch']),
                 net_given_possible=ratio(means['net_if_possible'],means['original_possible']))
    if np.isin(y,[0.,1.]).all():
        assert abs(means['headroom']-w@((mx[:,3]==0)&(mx[:,-1]==1)))<1.e-10
        means.update(rescue=ratio(means['found'],means['headroom']))
    aux=dict(value=(w@z).tolist(),oracle=(w@mx).tolist(),shuffle=(s@(w@y)).tolist(),events=means,
             marginal_switch=(w@changed).tolist(),marginal_gain=(w@np.maximum(inc,0)).tolist(),
             marginal_loss=(w@np.maximum(-inc,0)).tolist())
    return z,aux

def measures(a,b,z,rec,view):
    assert z['history']==a.desc() and z['future']==dict(b.desc(),labels=None)
    seq=order(a)
    assert seq.tolist()==rec['order']
    s,_=primary(a.scores,a.y,b.scores,a.w,z['choices'])
    assert {k:order_digest(x) for k,x in s.items()}==z['orders']
    w=b.w;y=b.y;n,t=y.shape
    inputs={};out={};raw=[]
    def chosen(k,g):
        h,r,u=g[:,BASIS].T
        local={'H':h,'S':r,'A':u,'S-A':r-u,'S-H':r-h,'A-H':u-h}
        inputs.update({(k+'/'+x if k else x):v for x,v in local.items()})
    for key,digest in rec['hashes'].items():
        u=winners(seq,s[key])
        assert token(u)==digest
        g,r=profile(y,w,u,seq,s[key])
        out[key]=r
        if key.startswith('Raw'):
            raw.append(g[:,BASIS])
        else:
            chosen('' if key=='Pair' else key,g)
    # Retain the full set of raw judge curves and descriptive pointwise
    # best grade within the bank at every width. No adaptive CI for a maximum.
    raw_key=[k for k in out if k.startswith('Raw')]
    assert len(raw)==len(b.judges)
    best_raw=np.max([out[k]['value'] for k in raw_key],axis=0)
    x=s['Pair']
    u=winners(seq,x)
    uni=uniform_curves(x[:,seq],y[:,seq])
    chosen('UniformTies',uni)
    out['uniform_value']=(w@uni).tolist()
    out['best_raw']=best_raw.tolist()
    best=np.maximum.accumulate(y[:,seq],axis=1)
    chosen('Oracle',best)
    for name,v in zip(('Random4','WithH4'),random_control(seq,x)):
        inputs[name]=(v*y).sum(1)
        inputs['S-'+name]=inputs['S']-inputs[name]
    for k in ['Pair','PairOffset']:
        inputs['Uniform'+k]=(y*top(s[k])).sum(1)
    for k,p in rec['plan'].items():
        inputs['Forecast'+k]=inputs[p['choose']]
    for k,h in rec['choose_H'].items():
        inputs['Switch'+k]=inputs['H'] if h else inputs['UniformPairOffset']
    names=list(inputs)
    for k in names:
        if k.startswith(('Switch','Forecast')):
            for baseline in (['H','UniformPair','UniformPairOffset'] if k.startswith('Switch') else list(ACTIONS)):
                inputs[k+'-'+baseline]=inputs[k]-inputs[baseline]
    for k in ['SwitchResolution','SwitchTraining','SwitchCV']:
        inputs[k+'-Margin']=inputs[k]-inputs['SwitchMargin']
    names=list(inputs)
    vals=np.column_stack(list(inputs.values()))*100.
    obs=view.reduce(vals)
    for key,i in zip(ACTIONS,BASIS):
        assert abs(obs.value[names.index(key)]-100*out['Pair']['value'][i])<1.e-9
    return dict(task=b.task,names=names,value=obs.value,draw=obs.draw,record=out,forecast=rec)

def combine(parts,amount):
    weights=np.array(list(amount.values()),float);weights/=weights.sum()
    names=next(iter(parts.values()))['names']
    assert all(u['names']==names for u in parts.values())
    entries=[parts[k] for k in amount]
    def avg(field):
        return sum(w*x[field] for w,x in zip(weights,entries))
    v=avg('value');d=avg('draw')
    cols={k:info(v[j],d[:,j]) for j,k in enumerate(names)}
    point=np.stack([r['value'] for r in entries])
    truths=point[:,[names.index(q) for q in GAPS]]
    top3=np.max(point[:,[names.index(q) for q in ACTIONS]],axis=1)
    forecasts={}
    for k in entries[0]['forecast']['plan']:
        pred=np.array([u['forecast']['plan'][k]['gaps'] for u in entries])
        delta=pred-truths
        forecasts[k]=dict(estimate=(weights@pred).tolist(),absolute=(weights@abs(delta)).tolist(),
                               correct=((abs(truths)>1.e-9)&(truths*pred>0)).sum(0).tolist(),
                               active=(abs(truths)>1.e-9).sum(0).tolist())
    regret={}
    for k in list(ACTIONS)+['Forecast'+key for key in forecasts]:
        regret[k]=float(weights@(top3-point[:,names.index(k)]))
    switch={}
    best2=np.max(point[:,[names.index(q) for q in ('H','UniformPairOffset')]],axis=1)
    for k in ['H','UniformPair','UniformPairOffset']+['Switch'+k for k in entries[0]['forecast']['choose_H']]:
        switch[k]=float(weights@(best2-point[:,names.index(k)]))
    delete={}
    if len(entries)>1:
        for j,k in enumerate(amount):
            delete[k]=((weights@truths-weights[j]*truths[j])/(1.-weights[j])).tolist()
    positive=all(cols[q]['low05']>0 for q in GAPS)
    substantial=positive and all(cols[q]['estimate']>=2. for q in GAPS) and all(min(u)>0 for u in delete.values())
    return dict(statistics=cols,forecast=forecasts,regret=regret,switch_regret=switch,
                delete=delete,positive=bool(positive),substantial=bool(substantial))

def report(parts,targets,scope,metadata):
    res={k:combine(parts,q) for k,q in targets.items()}
    rows={k:dict(task=v['task'],profiles=v['record'],locked_forecast=v['forecast'],
                 **combine(parts,{k:1.})) for k,v in parts.items()}
    z=dict(job=os.environ['SLURM_JOB_ID'],script=sha(Path(__file__)),inputs=metadata,
           summary=res,panels=rows,scope=scope,seed=SEED,draws=DRAWS)
    save(Path(os.environ['RANK_PRIVATE'])/f'expansion_{scope}.json',z)
    print('PASS',scope,len(rows))

def development():
    base=Shared()
    cases={}
    for src in SOURCES:
        lock=json.loads(LOCK[src].read_text())['panels']
        for k,(a,b) in sorted(read(src,True).items()):
            z=lock[k]
            rec=forecast(a,replace(b,y=None),z)
            u=measures(a,b,z,rec,base.view(b,b.w))
            cases[k]=u
            print('computed',k,flush=True)
    report(cases,strata(cases),'development',dict(proof=sha(TARGET),
                         rank=sha(ROOT/'rank2/expansion.py')))

def assessment():
    # Require a verified sealed expansion and a full score-only replay
    # before permitting the shared reader to request any withheld grade.
    before=sha(SEAL)
    seal=json.loads(SEAL.read_text())
    job=seal.pop('job')
    assert seal['pins']==pins() and seal['sealed'] is True
    compare(seal,obtain())
    assert sha(SEAL)==before and pins()==seal['pins']
    z=json.loads(AUX.read_text())['panels']
    all_tables,systems,_=read_tables(aux_grades(),z)
    v=proof()
    path=ROOT/'.bench/rank2'/v['job']/'components.json'
    assert sha(path)==v['groups']
    groups=np.array(json.loads(path.read_text())[1])
    base=Extended(groups,[b for a,b in all_tables.values()],DRAWS,SEED)
    cases={}
    for k in PRIMARY+EXPOSED:
        a,b=all_tables[k]
        assert a.systems==b.systems==systems
        a,b=restrict(a,systems),restrict(b,systems)
        cases[k]=measures(a,b,z[a.name],seal['forecast'][k],base.view(b,b.w))
        print('computed',k,flush=True)
    assert sha(SEAL)==before and pins()==seal['pins']
    report(cases,dict(five=dict.fromkeys(PRIMARY,1.),three=dict.fromkeys(CLEAN,1.)),'assessment',
           dict(job=job,lock=before,pins=pins()))

def tests():
    import itertools
    from rank2.identity_data import Table
    from rank2.identity_fit import decision
    from rank2.expansion import power
    rng=np.random.default_rng(7739)
    n=17;t=9;seq=rng.permutation(t)
    score=rng.integers(0,3,(n,t))
    u=winners(seq,score)
    y=rng.integers(0,2,(n,t)).astype(float)
    unif=uniform_curves(score[:,seq],y[:,seq])
    for m in range(1,t+1):
        assert np.array_equal(u[:,m-1],seq[np.argmax(score[:,seq[:m]],axis=1)])
        assert np.allclose((top(score[:,seq[:m]])*y[:,seq[:m]]).sum(1),unif[:,m-1])
    for i,probs in enumerate(random_control(seq,score)):
        reps=[]
        for menu in itertools.combinations(seq,4):
            if i and seq[0] not in menu:continue
            idx=np.argmax(score[:,menu],axis=1)
            reps.append(np.eye(t)[np.array(menu)[idx]])
        assert np.allclose(probs,np.mean(reps,axis=0),atol=1e-10)
    def create(key,side):
        ids=np.array([f'{key}_{side}_{i}' for i in range(n)])
        return Table(key,'oeg',list('ABCDEFGHI'),list('XY'),ids,
                     np.array([f'{side}_{i//2}' for i in range(n)]),
                     rng.integers(0,4,(n,t,2)).astype(float),rng.integers(0,2,(n,t)).astype(float))
    cases={}
    for k in ['aa','bb']:
        a,b=create(k,'history'),create(k,'future')
        masked=replace(b,y=None)
        z=decision(a,masked)
        f=forecast(a,masked,z)
        view=Resampling({k:b},draws=200,seed=102).view(b,b.w)
        val=measures(a,b,z,f,view)
        cases[k]=val
        for i,col in enumerate(GAPS):
            assert abs(val['value'][val['names'].index(col)]-
                   (val['value'][1]-val['value'][2 if i==0 else 0]))<1e-9
    report=combine(cases,dict(aa=1.,bb=1.))
    for k,v in report['regret'].items():assert v>=-1.e-10
    power({k:v['forecast'] for k,v in cases.items()},list(cases))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(RANK_PRIVATE=tmp,SLURM_JOB_ID='synthetic')
        globals()['report'](cases,dict(tests=dict.fromkeys(cases,1.)),'unit',{})
        dump=json.loads((Path(tmp)/'expansion_unit.json').read_text())
        assert set(dump['panels'])==set(cases) and dump['summary']['tests']==report
    print('PASS',n,t,len(cases),len(val['names']))

if __name__=='__main__':
    assert len(sys.argv)==2 and __debug__
    {'test':tests,'development':development,'assessment':assessment}[sys.argv[1]]()
