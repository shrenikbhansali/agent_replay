"""Independent replay and paired comparison of current-model memory readouts."""
from cl_recovery_score import *
from cl_delta_report import save,grouped,endpoint,DEST
from collections import defaultdict
from cl_calendar import seq,ORDERS
from scipy.stats import rankdata
import argparse,sys
KEYMATCH=('inv3','inv9','prob3','prob9','corr3','corr9','invprob3','logmax3','norm3','lex')
BOOK=['original','direct','cad','adacad','arr','cadgate','delta','two','rot','inv3','inv9','prob3','probrot','lex','corr3','fixedrot','fixed3','inv3_train']
def find_path(ds,m,s,k):
    p,=ROOT.glob(f'runs/recovery_{ds}_{m}_{s}_{k}_*/complete.json')
    return p.parent
def verify(dp,prev,c,info):
    d=load(dp/'complete.json')
    assert d['parent']==prev.name and d['parent_hash']==sha(prev/'complete.json')
    assert all(sha(dp/'code'/k)==v for k,v in load(dp/'hashes.json').items())
    assert d[c]['info']==inventory(info)and d[c]['sha']==sha(dp/(c+'.npz'))
    assert d['counts']['train']==d['counts']['steps']==0
    with np.load(dp/(c+'.npz'))as v:log=dict(v)
    assert all(np.isfinite(a).all()for a in log.values())
    raw,y,uid=endpoint(prev,c)
    assert list(uid)==info['ids'][:H]
    assert abs(raw-log['control']).max()<=.3
    assert np.sum(raw.argmax(-1)!=log['control'].argmax(-1))==d[c]['switch']
    assert log['code'].shape==(len(info['masked']),12,3)
    assert log['rotation'].shape==(len(info['active']),2,3)
    assert log['negative'].shape==(len(info['calibration'])//2,2,3)
    return log,y,uid,d

def auc(score,keep):
    a=score[keep,1];b=score[keep,2]
    L=len(a)
    return (rankdata(np.r_[a,b])[:L].mean()-(L+1)/2)/L
def labels(ds,s,c,info,y):
    v=info['values'][:3*H].reshape(H,3,4)
    diff=v[:,0]!=v[:,1]
    assert np.all(diff.sum(1)==1)
    true=diff.argmax(1)
    x=np.arange(H)
    assert np.array_equal(v[x,0,true],y[:,0]) and np.array_equal(v[x,1,true],y[:,2])
    idx={a[0]:a for a in data(ds,s,c,'test')}
    g=[]
    for i,j in enumerate(true):
        a=idx[info['ids'][i]]
        key=wording(a[2]['labels'][a[3]])
        assert inspect_prompt(info['active'][i*3])[1][j]==key
        assert key not in inspect_prompt(info['active'][i*3+2])[1]
        g.append(a[2]['group'])
    return true,np.array(g)
def histories(ds,m,s,tasks,folder):
    allrows=[];paired=[];delta=[];agree=[];costs=[];schedule=[];examples=[]
    for c in COHORTS:
        info=inputs(ds,s,c);lex=overlap(info['masked'])
        raw={};address={};groups=seq(ds,s)
        summary={}
        for k in tasks:
            dp=find_path(ds,m,s,k)
            z,y,uid,d=verify(dp,source(ds,m,s,k),c,info)
            pred,details,choice,confidence=decide(info,z,lex)
            true,g=labels(ds,s,c,info,y)
            keep=np.isin(g,groups) if c=='new'and k.startswith('sched')else np.ones(H,bool)
            f=dict(ds=ds,model=m,seed=s,cohort=c,history=k)
            if c=='old':
                costs.append(dict(ds=ds,model=m,seed=s,history=k,job=dp.name,total=d['total_s'],reload=max(d[q]['gap']for q in COHORTS),
                    switches=sum(d[q]['switch']for q in COHORTS),
                    **{'tokens_'+t:sum(d[q]['queries'][t]['tokens']for q in COHORTS)for t in ('code','rotation','negative')},**d['counts']))
            bad=pred['direct'][:,2]==y[:,0]
            wrong=pred['direct'][:,2]!=y[:,2]
            ok=pred['direct'][:,2]==y[:,2]
            raw[k]={};summary[k]={}
            for a,p in pred.items():
                t=indicators(np.eye(3)[p],y)
                t.update(recover_F=t['F']&bad,break_F=(~t['F'])&ok,edit_on_other=p[:,3]!=p[:,0])
                row=dict(method=a,**f,**{h:z[keep].mean()for h,z in t.items()})
                allrows.append(row);summary[k][a]=row
                if a in BOOK:raw[k][a]=t
                if a in confidence:
                    features=dict(auc=auc(confidence[a],keep),**details[a])
                    if a in choice:
                        j=choice[a];hit=true==j
                        features.update(key=hit[keep].mean(),stale_n=int((bad&keep).sum()),fail_n=int((wrong&keep).sum()),
                           key_stale=hit[bad&keep].mean()if (bad&keep).any()else np.nan,
                           key_fail=hit[wrong&keep].mean()if (wrong&keep).any()else np.nan,
                           key_pass=hit[ok&keep].mean()if (ok&keep).any()else np.nan)
                    else:features.update(key='',stale_n='',fail_n='',key_stale='',key_fail='',key_pass='')
                    agree.append(dict(method=a,**f,**features))
            keys=list(t)
            # Identify differences before averaging, by same request, split and checkpoint.
            for a in summary[k]:
                for ref in ['direct',PRIMARY]:
                    if ref==a:continue
                    paired.append(dict(method=a,**f,base=ref,**{t:summary[k][a][t]-summary[k][ref][t]for t in keys}))
            address[k]={a:choice[a]for a in KEYMATCH}
            np.savez_compressed(folder/f'out_{ds}_{s}_{c}_{k}.npz',gold=y,uid=uid,true=true,group=g,keys=list(choice),
                address=np.stack(list(choice.values())).astype('int8'),selection=list(pred),
                pred=np.stack(list(pred.values())).astype('int8'),score=confidence[PRIMARY].astype('float32'))
        for k,vs in address.items():
            for ref in ['warm','empty','other']:
                if ref not in address or k==ref:continue
                keep=np.isin(g,groups) if c=='new'and k.startswith('sched')else np.ones(H,bool)
                for a,j in vs.items():
                    cur=j[keep];pre=address[ref][a][keep];gold=true[keep]
                    delta.append(dict(method=a,ds=ds,model=m,seed=s,cohort=c,history=k,base=ref,
                        lost=((pre==gold)&(cur!=gold)).mean(),gained=((pre!=gold)&(cur==gold)).mean(),agreement=(pre==cur).mean(),
                        key_diff=(cur==gold).mean()-(pre==gold).mean()))
        if c=='new'and all(f'sched{v}'in address for v in range(5)):
            for a in BOOK:
                def measure(j):
                    h='sched'+str(j);q=raw[h][a]
                    t=np.stack([q[m]for m in ('F','R','all5','ordinary','stale')],axis=1)
                    if a in KEYMATCH:t=np.c_[t,address[h][a]==true]
                    return t
                z=np.stack([measure(a0)for a0 in range(5)])
                ii=np.flatnonzero(np.isin(g,groups))
                index=np.array([groups.index(v)for v in g[ii]])
                columns=['F','R','all5','ordinary','stale']+(['key']if a in KEYMATCH else [])
                for method,col in zip(columns,z.transpose(2,0,1)):
                    ages=[]
                    for pos in reversed(range(4)):
                        which=np.argsort(np.array(ORDERS)[:,pos])[index]
                        ages.append(col[which,ii].mean())
                    assert abs(np.mean(ages)-col[:4,ii].mean())<1e-8
                    schedule.append(dict(ds=ds,model=m,seed=s,method=a,outcome=method,
                            **{f'age{j}':v for j,v in enumerate(ages)},contrast=ages[-1]-ages[0],
                            blocked=np.mean(ages),spread=col[4,ii].mean(),gain=col[4,ii].mean()-np.mean(ages)))
    return allrows,keys,paired,delta,agree,costs,schedule

def collect(m='olmo1',sets=DSETS,seeds=SEEDS,tasks=None,part=None):
    folder=DEST/('recovery_'+m+(('_'+part)if part else ''))
    folder.mkdir(exist_ok=True,parents=True)
    tasks=tasks or (FULL if m=='olmo1'else TASKS)
    cols=['ds','model','cohort','history','method']
    cases=[];pairs=[];changes=[];quality=[];costs=[];schedule=[]
    for ds,s in product(sets,seeds):
        rows,keys,p,d,q,t,h=histories(ds,m,s,tasks,folder)
        cases+=rows;pairs+=p;changes+=d;quality+=q;costs+=t;schedule+=h
        print('recovered',ds,s,len(t),flush=True)
    averages=list(grouped(cases,cols,keys,True))
    diff=list(grouped(pairs,cols+['base'],keys,True))
    qkeys=['key','key_stale','key_fail','key_pass','auc','apply','ignore']
    addresses=list(grouped([r for r in quality if r['method']in KEYMATCH],cols,qkeys,True))
    if changes:save(folder/'identity_means.csv',list(grouped(changes,cols+['base'],['lost','gained','key_diff','agreement'],True)))
    if schedule:save(folder/'age_means.csv',list(grouped(schedule,['ds','model','method','outcome'],
        ['age0','age1','age2','age3','contrast','blocked','spread','gain'],True)))
    for kind,t in [('runs',cases),('pairs',pairs),('identity',changes),('costs',costs),('age',schedule),('diagnosis',quality),
                   ('means',averages),('diff',diff),('key_means',addresses)]:
        if t:save(folder/(kind+'.csv'),t)
    for ds in sets:
        print(ds,'new, F R J key, key_stale, auc, except where NA')
        for k in tasks:
            for a in (BOOK if k=='other'else ['direct',PRIMARY]):
                r,=[v for v in averages if v['ds']==ds and v['history']==k and v['cohort']=='new'and v['method']==a]
                L=[v for v in addresses if all(r[x]==v[x]for x in cols)]
                print(k,a,*[round(100*r[x],1)for x in ('F','R','all5')],*[round(100*u[x],1)for u in L for x in ('key','key_stale','auc')])
    print('checked',len(costs),'models',len(cases),'combinations')
if __name__=='__main__':
    a=sys.argv[1]
    if a=='pilot':collect(seeds=[11],tasks=['other'],part='pilot')
    else:collect(a)
