"""Strict common offsets, balanced assignment scores and 159 gate sensitivity."""
from cl_cube_report import read,expand
from cl_cube_eval import *
from cl_shift import compare,arc,cycle3,corr,EPS
from cl_delta_report import grouped,save,DEST
from collections import defaultdict
import argparse

def actions(q,cuts,lex):
    d,answers=calc(q,cuts,lex)
    n=len(d)
    combined=np.concatenate((q['match'],q['other'])).astype(np.float64)
    ordinary=q['blank'].astype(np.float64)
    default=np.tile(d[:,None],(2,M))
    audits=[]
    def add(name,val,use=None,calls=2):
        if use is None:use=np.ones(len(default),dtype=bool)
        target=np.where(use[:,None],val,default)
        answers[name]=np.stack((target[:n],target[n:],default[:n]),axis=1)
        audits.append(dict(rule=name,match_trigger=use[:n].mean(),other_trigger=use[n:].mean(),calls=calls))
    add('subtract_blank',(combined-np.tile(ordinary,(2,1,1))).argmax(2))
    # A single, unlabeled mean computed across requests and displayed values is transductive.
    add('population_mean',(combined-combined.mean((0,1),keepdims=True)).argmax(2),calls=0)
    for p,t in [('3',DESIGN['code3']),('9',DESIGN['code9']),('81',TABLE)]:
        v=combined[:,position(t)]
        base=v.mean(1,keepdims=True)
        val=(combined-base).argmax(2)
        add('shift'+p,val,calls=len(t)+int(p!='81'))
        key=corr(v,t)
        choice=TABLE.T[key.argmax(1)]
        if p!='81':
            s=estimate('code'+p,v)
            gate=gap(s)>cuts['inv'+p]
            add('gated'+p,val,gate,len(t)+2)
            add('corr'+p,choice,gap(key)>cuts['corr'+p],len(t)+1)
        # The feasibility rule needs no calibration observations and no target.
        mu=np.stack([cycle3(arc(v,w))[0]for w in t.T],axis=1)
        use=mu.max(1)>EPS
        assert np.all((mu>EPS).sum(1)<=1)
        assert np.all(~use|(key.argmax(1)==mu.argmax(1)))
        add('strict'+p,choice,use,len(t)+1)
    return d,answers,audits

def one(ds,m,s,k):
    base=dict(model=m,ds=ds,seed=s,task=k)
    q,cuts,lex,details,cost=read(ds,m,s,k)
    d,answers,acts=actions(q,cuts,lex)
    phase=calendar(k,ds,s)
    tab=population(ds,s)
    fields=[dict(**base,uid=z['uid'],slot=z['slot'],group=z['group'],phase=phase[z['group']])for z in tab]
    original=behavior(d,answers['original'],details)
    outcomes={name:behavior(d,val,details)for name,val in answers.items()}
    col,blank=details[:2]
    z=q['match'].astype(np.float64)
    state=compare(z,col)
    y=TABLE.T[col]
    assert np.array_equal(y,details[3])
    assert np.all(state['ok']>=original['F81'])
    for name,p in [('raw',None),('subtract_blank',q['blank']),('shift3',DESIGN['code3']),('shift9',DESIGN['code9']),('shift81',TABLE)]:
        if name=='raw':a=z;rule='original'
        elif name=='subtract_blank':a=z-p;rule=name
        else:a=z-z[:,position(p)].mean(1,keepdims=True);rule=name
        score=exact_margin(a,y)
        assert (score<=state['oracle']+EPS).all()
        assert (((score>0)<=outcomes[rule]['F81']) & ((score>=0)>=outcomes[rule]['F81'])).all()
        state[name+'_strict']=score>EPS
        state[name+'_margin']=score
    assert (state['shift81_strict']==state['restored']).all()
    state['F81']=original['F81'];state['failed']=~original['F81'];state['always_default']=original['always_default']
    state['potential']=state['ok']&state['failed']
    state['key_despite']=~state['ok']&state['code3_score_hit']
    for k1 in ('strict3','strict9','strict81'):
        # A globally feasible list must also be feasible on the subset with the same key.
        assert (state['ok']<=outcomes[k1]['F81']).all()
    state['strict3_F81']=outcomes['strict3']['F81']
    state['strict9_F81']=outcomes['strict9']['F81']
    rows=list(expand(fields,{},state))
    rate=[dict(**base,rule=name,**{h:v.mean()for h,v in vals.items()})for name,vals in outcomes.items()]
    contrasts=[]
    for c,raw in outcomes.items():
        if c not in ['corr3','corr9','shift3','shift9','shift81','gated3','gated9','strict3','strict9','strict81']:continue
        for other in ['original','direct','inv3','inv9','two','rot','corr3','corr9']:
            if c==other:continue
            diff={h:v.astype(float)-outcomes[other][h].astype(float) for h,v in raw.items()}
            contrasts.append(dict(**base,rule=c,against=other,**{h:v.mean()for h,v in diff.items()}))
    return rows,rate,contrasts,[dict(**base,**x)for x in acts],list(state),list(original)
def summarize(items,keys):
    out=[]
    for cols in [['model','ds','task'],['model','ds','task','seed']]:
        groups=defaultdict(list)
        for r in items:groups[tuple(r[h]for h in cols)].append(r)
        for a,group in groups.items():
            for sub in ('all','always_default','failed','potential','ok','impossible'):
                part=[r for r in group if sub=='all'or(sub=='impossible'and r['oracle']< -EPS)or r.get(sub)]
                if not part:continue
                info=dict(zip(cols,a))
                info.setdefault('seed','all')
                score={k:np.mean([r[k]for r in part])for k in keys}
                out.append(dict(**info,subset=sub,n=len(part),freq=len(part)/len(group),**score))
    return out

def collect(m='olmo1',sets=DSETS,seeds=SEEDS,tasks=None,label=''):
    if tasks is None:tasks=CUBEARMS if m=='olmo1'else TASKS
    out=DEST/('shift_'+m+label)
    items=[];rates=[];effects=[];activation=[]
    for ds,s,k in product(sets,seeds,tasks):
        rows,rate,diff,t,scores,keys=one(ds,m,s,k)
        items.extend(rows);rates.extend(rate);effects.extend(diff);activation.extend(t)
        print(ds,s,k,len(rows),flush=True)
    summary=summarize(items,scores)
    save(out/'items.csv',items)
    save(out/'support.csv',summary)
    groups=[r for r in summary if r['seed']!='all']
    save(out/'support_means.csv',list(grouped(groups,['model','ds','task','subset'],['n','freq',*scores],True)))
    for r in summary:
        if r['seed']=='all'and r['subset']in ('all','always_default','failed')and r['task']=='other':
            print(r['ds'],r['subset'],r['n'],*[round(r[k]*100,1)for k in ('F81','ok','near025','shift3_strict','shift9_strict','shift81_strict','code3_score_hit','key_despite')])
    for name,raw,cols,meas in [('rates',rates,['rule'],keys),('effects',effects,['rule','against'],keys),
                                ('trigger',activation,['rule'],['match_trigger','other_trigger','calls'])]:
        save(out/(name+'.csv'),raw)
        trial=list(grouped(raw,['model','ds','task',*cols],meas,True))
        assert all(q['n_runs']==len(seeds)for q in trial)
        save(out/(name+'_means.csv'),trial)
        if name=='rates':
            for r in trial:
                if r['task']=='other' and r['rule']in ('direct','corr3','shift9','gated9','strict3','strict9','strict81'):
                    print(r['ds'],r['rule'],*[round(r[h]*100,1)for h in ('F81','U81','J244','J5')])
    print('verified',len(items),'requests',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='olmo1')
    p.add_argument('--trial',action='store_true')
    a=p.parse_args()
    if a.trial:collect(a.model,('clinc',),(11,),('other',),'_trial')
    else:collect(a.model)
