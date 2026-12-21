"""334. Compare observed one-check runs to the frozen proposal support. Match by task and bootstrap tool-set groups."""
from graphonestats import world
from graphslate import ROOT,OUT,load,read,sha
from factor307 import read as csvread,write as table
from shop_summary import boot
import os,sys,numpy as np
def ident(m,a,p,v,seed):return f'live334_{m}_{a}_{p}_{v}_normal_full_{seed}_q{seed}'
def cases(m,a,p,v,s,z):
    name=ident(m,a,p,v,s)
    def tab(k):return csvread(OUT/f'eval_{name}_{k}.csv')
    report,=tab('report')
    d=ROOT/'runs'/(name+'_'+report['job'])
    data=read(d/'done.json');assert data['name']==name
    assert sha(d/'code'/'singlelive.py')==sha(ROOT/'src'/'singlelive.py')
    assert sha(d/'code'/'teach_grade.py')==sha(ROOT/'src'/'teach_grade.py')
    serv=tab('service')
    assert [x['uid']for x in serv]==z['train'] and all(int(t['checks'])in (0,1)and int(t['passed'])==int(t['first'])for t in serv)
    totals=tab('stages');feat=tab('cases')
    assert sum(int(x['checks'])for x in serv)==int(report['checks'])<=len(z['train'])
    assert sum(int(x['passed'])for x in serv)==int(report['pool'])==int(report['early'])
    ts={}
    for x in tab('summary'):
        agent=x['agent'];r=[item for item in feat if item['agent']==agent]
        assert [item['uid']for item in r]==z['dev']
        for k in ('first','joint'):
            y=np.array([float(t[k])for t in r]);assert abs(y.mean()-float(x[k]))<1.e-9
            ts[agent,k]=y
    return report,totals,ts
def run(m,a,mode='base'):
    z,D=load(m,a);Y,g,n=world(z,'dev')
    incl=Y.max(1).astype(bool);nt=len(Y)
    tasks=[('off','portable',[307]),('uniform','portable',[307])]
    if mode!='base':tasks.append(('uniform','live',[307]))
    rows=[];stats={};phase=[];pairs={}
    for p,v,seeds in tasks:
        key=p+'_'+v
        raw=[]
        for s in seeds:
            rep,rounds,ts=cases(m,a,p,v,str(s),z)
            for r in rounds:
                phase.append(dict(size=m,area=a,policy=key,seed=s,idx=r['idx'],passed=r['passed'],cost=r['cost'],n=r['n'],success=float(r['passed'])/int(r['n'])))
            raw.append(ts)
            for (agent,k),val in ts.items():
                row=dict(size=m,area=a,policy=key,seed=s,agent=agent,k=k,success=float(val.mean()),wins=int(val.sum()),
                    covered=int(incl.sum()),outside=int(val[~incl].sum()),outside_rate=float(val[~incl].mean()),inside_rate=float(val[incl].mean()),
                    checks=rep['checks'],approved=rep['pool'],all=len(z['train']),calls=rep['probes'],steps=rep['steps'])
                rows.append(row)
                if k=='first'and agent=='full':print('cell',m,a,key,s,round(val.mean()*100.,3),int(val.sum()),int(val[~incl].sum()),int((~incl).sum()),rep['pool'],rep['checks'],flush=True)
        for agent,k in raw[0]:
            stats[key,agent,k]=np.mean([t[agent,k]for t in raw],axis=0)
    for k in ['first','joint']:
        for agent in ['full','cheap','model','portable','rules']:
            pairs['train_'+agent+'_'+k]=stats['uniform_portable',agent,k]-stats['off_portable',agent,k]
        for p,v,q in tasks:
            key=p+'_'+v
            for agent in ['cheap','portable','model_memory','rules']:
                pairs[key+'_full_vs_'+agent+'_'+k]=stats[key,'full',k]-stats[key,agent,k]
        if mode!='base':pairs['deployment_'+k]=stats['uniform_portable','full',k]-stats['uniform_live','full',k]
    group=boot(pairs,g)
    for item in group:
        if item['contrast']in ('train_full_first','train_full_joint','deployment_first','deployment_joint'):
            print('diff',m,a,item['contrast'],*[round(100.*item[k],3)for k in ('mean','low','high')],flush=True)
    for k,t in [('study',rows),('phases',phase),('groups',group)]:
        d=OUT/f'single334_{m}_{a}_{mode}_{k}.csv'
        assert not d.exists()
        table(d,t)
if __name__=='__main__':run(*sys.argv[1:])

