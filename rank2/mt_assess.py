"""WMT frozen decision study. No optimization of the selection rule on assessment."""
import json,os
from pathlib import Path
import numpy as np
from rank2.mt_data import samples,metadata,SEL,ENROLL,ROOT,sha
from rank2.mt_select import adjust,VARIANTS
from rank2.mt_eval import top,utility,choose,group_weights,coupled
from rank2.mt_lock import verify
from rank2.mt_inference import SEED,DRAWS,Resampling,average,field,forecast,interval,limits
from rank2.decision import save

REFIT=['Full','Pair','Two','Eight','RRP']
CHANGE=['SystemChange','Improved','Harmed','MeanAbsolute']
CONTEXT=['Uniform','FixedSystem','HumanOracle','FieldOracle']

def measure(d,rater,w,z,view):
    assert d.models==z['models'] and d.systems==z['systems'] and d.part=='assess'
    s=d.scores;h=d.grade(rater);n,t,j=s.shape
    f=utility(s,h)
    A=(top(s)*h[:,:,None]).sum(1)
    assert np.max(abs(A-f[:,-1]))<1.e-10
    judged=view.reduce(A)
    actions={k:v['choice'] for k,v in z['choices'].items()}
    a,b=actions['Full'],actions['Pair']
    changes=coupled(s,h,a,b)
    assert np.allclose(changes.sum(1),0.) if a==b else True
    maxfield=int(choose(judged.value))
    own=np.column_stack([A[:,i] for i in actions.values()])
    values=np.column_stack([own,h.mean(1),h[:,z['system_choice']],h.max(1),A[:,maxfield],changes])
    names=list(actions)+CONTEXT+CHANGE
    result=view.reduce(values)
    primary=judged[a]-judged[b]
    assert np.max(abs(primary.draw-(result[names.index('Full')]-result[names.index('Pair')]).draw))<1.e-9
    curves=np.einsum('n,nkj->jk',w,f)
    assert np.max(abs(curves[:,-1]-judged.value))<1.e-10
    out=dict(year=d.year,lp=d.lp,unit=d.unit,variant=z['variant'],t=t,n=n,j=j,documents=len(view.ids),
        fingerprint=d.fingerprint(),rater=rater,models=d.models,actions=actions,
        assessment_oracle=maxfield,uniform_system=float(w@h.mean(1)),
        curves=curves.tolist(),primary=primary.brief(),scores=field(result,names),
        oracle_regret={k:float(judged.value.max()-judged.value[u]) for k,u in actions.items()})
    for idx,key in enumerate(CHANGE):
        assert abs(out['scores'][key]['value']-w@changes[:,idx])<1.e-10
    assert abs(primary.value)<out['scores']['MeanAbsolute']['value']+1.e-9
    return out,judged,{name:result[i] for i,name in enumerate(names)}

def predict_report(z,measured):
    y=measured.value
    a,b=[z['choices'][q]['choice'] for q in ('Full','Pair')]
    i,j=np.triu_indices(len(y),1)
    u=z['forecast']
    point=float(y[a]-y[b])
    field_error={}
    for k,v in u['centered'].items():
        d=v-y
        field_error[k]=float(np.mean(abs(d[i]-d[j])))
    return dict(truth=point,change=a!=b,gain=u['gain'],field=field_error)

def refit(z,a,b):
    """Keep fixed assessments, then independently change selection and assessment weights."""
    assert b.shape[1]==len(REFIT) and len(a.draw)%len(b)==0
    rows=np.arange(len(a.draw))
    c=b[rows%len(b)]
    fix=a.value[b]
    joint=a.draw[rows[:,None],c]
    avg=np.column_stack([a.draw[:,z['choices'][m]['choice']] for m in REFIT])
    return dict(select=fix,joint=joint,base=avg)

def simulate(rows):
    out={}
    for k in ['select','joint','base']:
        M=np.mean([r[k] for r in rows],axis=0)
        v=M[:,0]-M[:,1]
        out[k]=dict(mean=float(v.mean()),ci=interval(v),sd=float(v.std(ddof=1)),
            positive=float((v>1.e-12).mean()),tie=float((abs(v)<=1.e-12).mean()),
            controls={name:dict(mean=float(x.mean()),ci=interval(x))
                for x,name in zip((M-M[:,1:2]).T,REFIT)})
    return out

def summarize(keys,arr,outputs,forecasts,refits):
    target={name:average([arr[k][name] for k in keys]) for name in arr[keys[0]]}
    assert all(set(arr[k])==set(target) for k in keys)
    h=[outputs[k] for k in keys]
    changes=sum(v['actions']['Pair']!=v['actions']['Full'] for v in h)
    x=np.array([v['primary']['value'] for v in h])
    primary=target['Full']-target['Pair']
    assert abs(primary.value-x.mean())<1.e-10
    assert np.allclose((target['Full']-target['Two']).draw+(target['Two']-target['Pair']).draw,primary.draw)
    out=dict(panels=len(keys),rows=sum(v['n'] for v in h),switch=changes,
        positive=int((x>1.e-12).sum()),negative=int((x< -1.e-12).sum()),
        absolute=float(abs(x).mean()),max_drop=float(x.min()),max_gain=float(x.max()),
        primary=primary.brief(),full_two=(target['Full']-target['Two']).brief(),
        scores={k:v.brief() for k,v in target.items()},
        versusPair={k:(v-target['Pair']).brief() for k,v in target.items() if k not in CHANGE},
        oracle_regret={k:float(target['FieldOracle'].value-v.value) for k,v in target.items() if k not in CHANGE})
    if refits:
        out['resampled']=simulate([refits[k] for k in keys])
        out['forecast']={v:forecast([forecasts[k] for k in keys],v) for v in forecasts[keys[0]]['gain']}
        m=out['resampled']['base']
        assert np.allclose(m['ci'],out['primary']['ci'])
    return out

def assessment(data,variant,base,rng,bank):
    choice=base['panels'] if variant=='main' else base['variants'][variant]
    summaries={};panels={};effects={};forecasts={};refits={}
    for key,d in data.items():
        args=adjust(d,variant,'assess')
        if args is None:continue
        d,rater,w=args
        item=choice[key]
        view=rng.view(d,w)
        output,z,eff=measure(d,rater,w,item,view)
        if variant=='main':
            forecasts[key]=output['forecast']=predict_report(item,z)
            refits[key]=refit(item,z,bank[key])
            output['resampled']=simulate([refits[key]])
        panels[key]=output;effects[key]=eff
    assert set(panels)==set(choice)
    for unit in ('esa','mqm'):
        for year in ('both','wmt24','wmt25'):
            keys=sorted(k for k,v in panels.items() if (year=='both' or v['year']==year) and v['unit']==unit)
            if keys:summaries[year+'-'+unit]=summarize(keys,effects,panels,forecasts,refits)
    return dict(panels=panels,summary=summaries)

def main():
    from rank2.cross_lock import validate
    from rank2.label_run import LOCK as LABELS
    from rank2.label_cross import LOCK as CROSS
    validate()
    m=metadata();base=verify()
    data={d.key:d for d in samples('assess',meta=m)}
    rng=Resampling(data)
    path=ROOT/'.bench/rank2'/base['job']/'refits.npz'
    code={k:sha(ROOT/'rank2'/k) for k in ('mt_inference.py','mt_assess.py')}
    result=dict(job=os.environ['SLURM_JOB_ID'],code=code,seed=SEED,draws=DRAWS,groups=len(rng.groups),
                locks=[sha(q) for q in (SEL,ENROLL,LABELS,CROSS)],analyses={})
    out=Path(os.environ['RANK_PRIVATE'])
    with np.load(path) as bank:
        for variant in VARIANTS:
            source=data if variant not in ('trim','organizers') else {
                d.key:d for d in samples('assess',which=variant,meta=m)}
            z=assessment(source,variant,base,rng,bank)
            result['analyses'][variant]=z
            save(out/'wmt.json',result)
            print('completed',variant,list(z['summary']),flush=True)
    assert tuple(result['analyses'])==tuple(VARIANTS)
    main=result['analyses']['main']['summary']
    assert main['both-esa']['rows']==4993 and main['both-mqm']['rows']==1002
    for k,v in main.items():print(k,v['switch'],v['primary'])
    print('PASS',DRAWS,len(rng.groups))
if __name__=='__main__':main()
