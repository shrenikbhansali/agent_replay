"""Assess the 253 frozen WMT25 incumbent decisions and scores-only warnings."""
from pathlib import Path
import os,json
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from rank2.mt_data import samples,SEL,ROOT,sha
from rank2.mt_eval import group_weights,top,utility
from rank2.mt_inference import Resampling,SEED,DRAWS,average,limits,interval
from rank2.mt_lock import verify
from rank2.label_lock import check_incoming
from rank2.incoming import LOCK,B
from rank2.mt_admission import check_admission,RULES,IDS
from rank2.mt_verify import check
from rank2 import mt_source
from rank2.decision import save

def source(data):
    ids={}
    def callback(d,i,j,p,q):
        assert None not in (p,q)
        assert (d.key,i,j) not in ids
        ids[d.key,i,j]=p==q
    assert sha(mt_source.HUMAN)==mt_source.SOURCE
    result=mt_source.join(list(data.values()),callback=callback)
    matrices={}
    for k,d in data.items():
        stats=result[k]
        n,t=d.scores.shape[:2]
        assert stats['source_exact']==stats['aligned']==n
        assert stats['same_order']==stats['n_ratings_2']==stats['target_exact']==stats['both_id']==n*t
        matrices[k]=np.array([[ids[k,i,j] for j in range(t)] for i in range(n)])
        assert matrices[k].sum()==stats['same_id']
    return result,matrices

def winner(s,y):
    return (top(s)*y[:,:,None]).sum(1)

def delta(a,b):
    return (a-b).brief()

def fixed(d,y,w,base,entrant,shy,z,choices,rng):
    """All judges from selection, deployed on the reduced and original translation pools."""
    view=rng.view(d,w)
    s=d.scores;q=top(s)
    f=utility(s,y);t=s.shape[1];n=len(y)
    hold=np.arange(t)!=shy
    reduced=utility(s[:,hold],y[:,hold])
    u=view.reduce(f[:,-1]);v=view.reduce(reduced[:,-1])
    exp=view.reduce(q[:,shy])
    baseline=view.reduce(f[:,0,0])
    two=view.reduce(f[:,1])
    curves=np.einsum('i,ikj->kj',w,f)
    before=np.einsum('i,ikj->kj',w,reduced)
    rate=np.arange(1,t)[:,None]/t
    # Conditional expectation given inclusion. At K=1 it must equal this system's mean.
    include=np.vstack([(curves[:-1]-(1-rate)*before)/rate,curves[-1]])
    assert abs(include[0]-w@y[:,shy]).max()<1.e-9
    assert include.min()>-1.e-9 and include.max()<100+1.e-9
    p,a=choices['Pair'],choices['Full']
    large=u[a]-u[p];small=v[a]-v[p]
    output=dict(n=n,documents=len(view.ids),uniform=baseline.brief(),shy=view.reduce(y[:,shy]).brief(),
        pair=p,full=a,gain=large.brief(),incumbent_gain=small.brief(),interaction=(large-small).brief(),
        original_gain=delta(u[base['Full']],u[base['Pair']]),by_judge={})
    for i,j in enumerate(d.models):
        output['by_judge'][j]=dict(
            exposure=exp[i].full(),two_uniform=(two[i]-baseline).full(),full_uniform=(u[i]-baseline).full(),
            recovery=(v[i]-u[i]).full(),full=u[i].brief(),incumbent=v[i].brief(),
            curve=curves[:,i].tolist(),excluding=before[:,i].tolist(),including=include[:,i].tolist())
    if z is not None:
        r=z['bho']
        picks=np.load(ROOT/'.bench/rank2'/z['job']/'bho.npy')
        assert picks.shape==(B,len(RULES))
        def replay(u):
            h,l=picks[:,-1],picks[:,0]
            direct=u.value[h]-u.value[l]
            joint=u.draw[np.arange(B),h]-u.draw[np.arange(B),l]
            return direct,joint
        x,y=replay(u);xx,yy=replay(v)
        def brief(a,b):
            return dict(mean=float(a.mean()),ci=interval(a),joint=float(b.mean()),joint_ci=interval(b),
                positive=float((a>1.e-12).mean()),negative=float((a< -1.e-12).mean()))
        output['refits']=dict(draws=B,full=brief(x,y),incumbent=brief(xx,yy),interaction=brief(x-xx,y-yy))
        for arm,qty in zip(('full','incumbent'),(u,v)):
            diff=np.subtract(r['freq']['Full'],r['freq']['Pair'])
            assert abs(output['refits'][arm]['mean']-qty.value@diff)<1.e-10
    return output

def case(d,source_repeat,z,base,rule,rng,action,variants):
    shy=d.systems.index('Shy');both=~source_repeat[:,shy]
    om=action['Shy']['choice']
    out={}
    chosen=[('main',d,0,group_weights(d.groups)),('segment',d,0,np.ones(len(both))/len(both)),
        ('rater1',d,1,group_weights(d.groups)),('rater2',d,2,group_weights(d.groups))]
    for label,eligible in [('distinct',both),('repeat',~both)]:
        if len(np.unique(d.groups[eligible]))<2:continue
        e=d.restriction(eligible)
        chosen.append((label,e,0,group_weights(e.groups)))
    for label,e,rater,w in chosen:
        v=fixed(e,e.grade(rater),w,base,rule,shy,z if label=='main' else None,om,rng)
        if label in ('segment','rater1','rater2'):
            name={'segment':'segment','rater1':'second','rater2':'first'}[label]
            chooser=z['bho']['fixed'][{'segment':'segment','rater1':'rater2','rater2':'rater1'}[label]]
            b={m:x['choice'] for m,x in variants[name][d.key]['choices'].items()}
            t=fixed(e,e.grade(rater),w,b,rule,shy,None,chooser,rng)
            v['refit_variant']={k:t[k] for k in ['full','pair','gain','incumbent_gain','interaction','original_gain']}
        out[label]=v
    return out

def assess_row(d,y,w,slot,old,new,all_choices,V):
    s=d.scores;t=s.shape[1]
    hold=np.arange(t)!=slot
    reduced=winner(s[:,hold],y[:,hold])
    withall=winner(s,y)
    x=w@withall;o=w@reduced
    mix=np.array(new['mixed'])
    ids=new['choice']
    values={k:float(x[j]) for k,j in ids.items()}
    values.update(Mix=float(x@mix),FullAll=float(x[all_choices['Full']]),PairAll=float(x[all_choices['Pair']]))
    regret={k:float(x.max()-v) for k,v in values.items()}
    hi=np.array(new['robust_regret'])
    bound={k:float(hi[i]) for k,i in ids.items()}
    bound['Mix']=new['mixed_hi']
    shifts={}
    holdpair=ids['Pair'];holdfull=ids['Full']
    rowgain=withall[:,holdfull]-withall[:,holdpair]
    oldgain=reduced[:,holdfull]-reduced[:,holdpair]
    contrast=V.reduce(np.column_stack([rowgain,oldgain,rowgain-oldgain,
        reduced[:,holdpair]-withall[:,holdpair]]))
    for k,i in old['choice'].items():
        a=all_choices[k]
        assert ids[k]==i
        shifts[k]=dict(change=bool(a!=i),before=float(o[i]),after=float(x[i]),updated=float(x[a]),
            entry=float(x[i]-o[i]),reselect=float(x[a]-x[i]),overall=float(x[a]-o[i]))
    metrics=dict(gain=contrast[0].brief(),old=contrast[1].brief(),
        interaction=contrast[2].brief(),pair_loss=contrast[3].brief())
    assert abs(metrics['gain']['value']-(values['Full']-values['Pair']))<1.e-9
    return dict(choice=ids,metrics=metrics,regret=regret,bound=bound,alerts=new['alert'],scores=values,
        field_max=float(x.max()),shifts=shifts,incumbent=o.tolist(),full=x.tolist(),
        entrant_grade=float(w@y[:,slot]),selection_score=old['scores']['Pair'][holdpair],
        exposure=(w@top(s)[:,slot]).tolist()),contrast

def describe(x):
    a=np.asarray(x,float)
    return dict(mean=float(a.mean()),minimum=float(a.min()),maximum=float(a.max()),
        quartiles=np.quantile(a,[.25,.5,.75]).tolist())

def warnings(selected):
    # AP over complete threshold tie blocks, top-10 tiebreak lexicographic.
    rows=[selected[k] for k in sorted(selected)]
    loss=np.array([v['metrics']['pair_loss']['value'] for v in rows])
    positives=loss>10.
    c=int(positives.sum())
    out=dict(count=c,all=len(loss),methods={})
    for k in rows[0]['alerts']:
        x=np.array([v['alerts'][k] for v in rows])
        ix=np.argsort(-x,kind='stable')
        u=x[ix];b=positives[ix]
        h=dict(spearman=float(spearmanr(x,loss).statistic)) if np.ptp(x)>0 else dict(spearman=None)
        if c:
            ends=np.flatnonzero(np.r_[u[:-1]!=u[1:],True])
            hit=np.cumsum(b)[ends]
            ap=np.diff(np.r_[0,hit])@(hit/(ends+1.))/c
            h.update(ap=float(ap),false_top10=int((~b[:10]).sum()),top10=[list(sorted(selected)[i]) for i in ix[:10]])
        out['methods'][k]=h
    return out

def summarize(data):
    lists=defaultdict(list)
    for (k,e),v in data.items():lists[k].append(v)
    def stats(fn):
        rows=[fn(v) for v in data.values()]
        panels=[np.mean([fn(v) for v in vs]) for vs in lists.values()]
        return dict(rows=describe(rows),panels=describe(panels))
    out=dict(n=len(data),panel_count=len(lists),metrics={},policies={},shifts={},criteria={})
    first=next(iter(data.values()))
    for met in first['metrics']:
        out['metrics'][met]=stats(lambda r:r['metrics'][met]['value'])
    for rule in RULES:
        out['shifts'][rule]={k:stats(lambda r:r['shifts'][rule][k]) for k in first['shifts'][rule]}
        out['criteria'][rule]=dict(switch=sum(v['choice'][rule]!=v['choice']['Full'] for v in data.values()),
            gain=stats(lambda r:r['scores']['Full']-r['scores'][rule]))
    for rule in first['scores']:
        a=dict(utility=stats(lambda r:r['scores'][rule]),regret=stats(lambda r:r['regret'][rule]))
        if rule in first['bound']:
            a['overshoot']=stats(lambda r:r['bound'][rule]-r['regret'][rule])
            a['under']=sum(v['bound'][rule]+1.e-9<v['regret'][rule] for v in data.values())
        worst=max(v['regret'][rule] for v in data.values())
        a['worst']=[list(i) for i,v in data.items() if v['regret'][rule]+1.e-9>=worst]
        out['policies'][rule]=a
    return out

def main():
    report=check()['analyses']['main']['panels']
    z=check_incoming();a=check_admission()['panels'];base=verify()
    data={d.key:d for d in samples('assess')}
    rng=Resampling(data)
    keep={k:d for k,d in data.items() if k in a}
    checks,repeats=source(keep)
    panels={};rows={};macro=[];smacro=[];omacro=[]
    for k,d in keep.items():
        assert d.fingerprint()==report[k]['fingerprint']
        w=group_weights(d.groups);y=d.grade()
        view=rng.view(d,w)
        baseline=a[k]['full']
        names=d.systems
        shy=names.index('Shy');new=z['panels'][k]
        old=a[k]['omit']
        vals={};effects=[];others=[]
        for i,name in enumerate(names):
            r,x=assess_row(d,y,w,i,old[name],new[name],baseline,view)
            vals[name]=rows[d.lp,name]=r
            effects.append(x)
            if i!=shy:others.append(x)
            else:smacro.append(x)
        macro.append(average(effects));omacro.append(average(others))
        def contrast(m):return {nm:m[i].brief() for i,nm in enumerate(('gain','old','interaction','pair_loss'))}
        one=fixed(d,y,w,baseline,None,shy,None,new['Shy']['choice'],rng)
        for m,c in zip(d.models,report[k]['curves']):
            assert np.max(abs(np.array(c)-one['by_judge'][m]['curve']))<1.e-9
        assert abs(one['interaction']['value']-vals['Shy']['metrics']['interaction']['value'])<1.e-9
        costs=dict(full_calls=base['panels'][k]['costs']['calls'],full_labels=base['panels'][k]['costs']['slots'],
            delete_calls=a[k]['calls'],delete_labels=a[k]['labels'],ratings_per_slot=len(d.humans))
        panel=dict(key=k,models=d.models,systems=names,annotation=checks[k],shy=one,
                   omissions=vals,summary=contrast(macro[-1]),cost=costs)
        if d.lp=='en-bho_IN':
            panel['special']=case(d,repeats[k],z,baseline,None,rng,new,base['variants'])
            assert panel['special']['main']['gain']==one['gain']
        panels[d.lp]=panel
        print('completed',d.lp,len(vals),flush=True)
    assert len(rows)==253 and len(panels)==len(smacro)==14
    cases={k:v for k,v in rows.items() if v['metrics']['pair_loss']['value']>10}
    other={k:v for k,v in rows.items() if k[0]!='en-bho_IN'}
    allgroups={'all':rows,'shy':{k:v for k,v in rows.items() if k[1]=='Shy'},
        'others':{k:v for k,v in rows.items() if k[1]!='Shy'},'leave_bho':other,
        'bho_other':{k:v for k,v in rows.items() if k[0]=='en-bho_IN' and k[1]!='Shy'}}
    analysis={k:summarize(v) for k,v in allgroups.items()}
    for name,items in [('all',macro),('shy',smacro),('others',omacro)]:
        stats=analysis[name]
        stats['contrasts']=contrast(average(items))
        for m,x in stats['contrasts'].items():
            assert abs(x['value']-stats['metrics'][m]['panels']['mean'])<1.e-8
    out=dict(job=os.environ['SLURM_JOB_ID'],code={p:sha(ROOT/'rank2'/p) for p in ['mt_source.py',
        'mt_entrants.py','mt_inference.py']},primary=sha(SEL),omissions=sha(IDS),policies=sha(LOCK),
        seed=SEED,draws=DRAWS,reference=mt_source.SOURCE,panels=panels,summary=analysis,
        drops=[list(k) for k in cases],detection=dict(all=warnings(rows),leave_bho=warnings(other)))
    save(Path(os.environ['RANK_PRIVATE'])/'entrants.json',out)
    print('PASS',len(rows),len(panels),len(cases))

if __name__=='__main__':main()
