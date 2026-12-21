"""Paired seeds for ranked and neutral menus in BabyAI. No outcome filtering."""
import sqlite3,sys,os,collections,itertools,functools
import play779 as trial
from play779 import ROOT,Path,hx,sha,put,load,fit,src,env
from audit514 import write
import numpy as np
OUT=ROOT/'results/program/780'
DRAWS=10000
METRICS=('win','won12','reward','truncated','cmds','actions','native','calls','inputs','outputs','tokens','first_move',
         'first_reply','first_picked','first_accept','first_active','changed','valid_share','follow_share','rule_share',
         'memory_share','active_share','first_top','visits','silent')
TESTS=('win','reward','won12','actions','tokens','first_reply','first_picked','first_accept','first_top','valid_share')
def measures(x):
    n=x['cmds']
    assert n*2==x['actions']and x['queries']==n and x['visits']<=n and x['valid']==x['legal']+n
    t={**x,'valid_share':x['legal']/n,'changed':x['moved']/n,'rule_share':x['rule']/n,'follow_share':x['follows']/n,
       'memory_share':x['memory']/n,'active_share':x['active']/n,'first_active':x['first_initial'],'tokens':x['inputs']+x['outputs']}
    return [t[k]for k in METRICS]
def plans(m,block):
    calls=[('fixed','first','IT')]
    variants={'main':'NRB','base':'NRBS','all':'NRBS'}[block]
    calls.extend((m,v,'NR')for v in variants)
    if block=='all':calls.extend((m,v,'HM')for v in 'BR')
    return calls
def gather(m,block):
    refs={};cases={};names=[]
    order=plans(m,block)
    assert all((trial.dest(*k)/'checked.json').exists()for k in order)
    _,doc,_=env.read()
    for triple in order:
        data,z,h=trial.access(*triple)
        refs['.'.join(triple)]=h
        _,v,w=triple
        assert len(data)==len(w)*896 and all(r['weights']==v and r['view']in w for r in data)
        names.extend([c if v=='first'else v+c for c in w])
        for r in data:
            k=(r['level'],r['seed'])
            assert r['case']==hx(k)in doc['entries']
            name=r['view']if v=='first'else v+r['view']
            row=cases.setdefault(k,{})
            assert name not in row
            assert all(r[f]==doc['entries'][r['case']][f]for f in ['level','group','familiar','conventional','same_initial'])
            if row:
                y=next(iter(row.values()))
                assert all(r[f]==y[f]for f in ('case','first_context','first_rule','first_initial','mission'))
            row[name]=r
    assert set(cases)==set(env.entries(doc['groups']))and len(names)==len(set(names))
    assert all(set(row)==set(names)for row in cases.values())
    return refs,cases,names,doc['groups']
def effects(names):
    q={}
    for v in 'NRBS':
        if v+'R'in names:q[v+'.deploy']={v+'R':1,v+'N':-1}
    for x,y in ('RN','RB','NB','RS','NS','BS'):
        if x+'R'in names and y+'R'in names:
            q[x+'-'+y+'.interaction']={x+'R':1,x+'N':-1,y+'R':-1,y+'N':1}
            for w in 'RN':q[x+'-'+y+'.'+w]={x+w:1,y+w:-1}
    for u in names:
        if len(u)!=2:continue
        for ref in ['T','I','NN','BR']:
            if u!=ref:q[u+'-'+ref]={u:1,ref:-1}
    if 'RM'in names:
        for v in 'RB':
            for a,b in ('RM','RH','MN','HN'):
                q[v+'.'+a+'-'+b]={v+a:1,v+b:-1}
        for a,b in ('RM','RH','MN','HN'):
            q['R-B.'+a+'-'+b]={'R'+a:1,'R'+b:-1,'B'+a:-1,'B'+b:1}
    assert all(sum(x.values())==0 and set(x)<=set(names)for x in q.values())
    return q
def mean_summary(m,category,names,arr,base):
    assert arr.shape==(len(names),len(METRICS))
    return [dict(model=m,group=category,system=u,**base,**dict(zip(METRICS,vals,strict=True)))for u,vals in zip(names,arr,strict=True)]
def analyze(m,cases,names,levels):
    keys=sorted(cases)
    index={k:i for i,k in enumerate(keys)}
    cube=np.array([[measures(cases[k][u])for u in names]for k in keys],float)
    assert cube.shape==(896,len(names),len(METRICS))
    opts=effects(names)
    coeff=np.asarray([[x.get(k,0)for k in names]for x in opts.values()])
    rng=np.random.default_rng(12780)
    mult=rng.multinomial(32,[1/32]*32,size=DRAWS)/32
    steps={};raw=[];stats=[];diff=[];by_level=[];by_case=[];transitions=[]
    for name,ids in [*levels.items(),('dependent',levels['earlier']+levels['incoming']),('all',sorted({k[0]for k in keys}))]:
        ix=np.array([[index[level,seed]for seed in env.SERVE]for level in ids])
        panel=cube[ix]
        assert panel.shape[:2]==(len(ids),32)
        means=panel.mean((0,1));seed=panel.mean(0)
        complete=dict(n=ix.size,levels=len(ids))
        stats.extend(mean_summary(m,name,names,means,complete))
        steps[name]=seed
        for label,attr in [('new_mission','familiar'),('new_start','same_initial')]:
            mask=[index[k]for k in keys if k[0]in ids and not cases[k]['T'][attr]]
            if mask:
                sub=dict(n=len(mask),levels=len({keys[x][0]for x in mask}))
                stats.extend(mean_summary(m,name+'_'+label,names,cube[mask].mean(0),sub))
        if name in ('earlier','incoming','untrained'):
            for li,level in enumerate(ids):
                local=panel[li].mean(0)
                by_level.extend(mean_summary(m,name,names,local,dict(level=level,n=32)))
                for pos,y in enumerate(names):
                    for neg,x in enumerate(names[:pos]):
                        # Count all four outcomes on identical missions.
                        s=panel[li,:,pos,0]+2*panel[li,:,neg,0]
                        assert set(s)<={0,1,2,3}
                        h=np.bincount(s.astype(int),minlength=4)
                        transitions.append(dict(m=m,group=name,level=level,plus=y,minus=x,neither=h[0],gain=h[1],loss=h[2],both=h[3]))
    steps['earlier-incoming']=steps['earlier']-steps['incoming']
    for g,mat in steps.items():
        for met in TESTS:
            a=mat[:,:,METRICS.index(met)]@coeff.T
            val=a.mean(0)
            lo,hi=np.quantile(mult@a,[.025,.975],axis=0)
            for x,v,l,h in zip(opts,val,lo,hi,strict=True):diff.append(dict(model=m,group=g,contrast=x,metric=met,estimate=v,lo=l,hi=h))
    for k in keys:
        level,seed=k;row=cases[k]
        for u,v in row.items():
            raw.append(dict(system=u,**v))
        for w in 'NRBS':
            if w+'R'not in names:continue
            a,b=row[w+'N'],row[w+'R']
            assert a['first_move']==0
            by_case.append(dict(m=m,group=a['group'],level=level,seed=seed,learner=w,case=a['case'],
                 familiar=a['familiar'],same_initial=a['same_initial'],first_move=b['first_move'],
                 first_diff=int(a['first_cmd']!=b['first_cmd']),both=a['win']*b['win'],effect=b['win']-a['win']))
    return dict(means=stats,effects=diff,levels=by_level,paired=transitions,data=raw,changes=by_case)
def run(m,block):
    assert m in ('olmo1','olmo7')
    headers=trial.pins(m);headers['files']['src/score780.py']=sha(Path(__file__))
    refs,cases,names,groups=gather(m,block)
    tables=analyze(m,cases,names,groups)
    d=OUT/m/block;d.mkdir(parents=True,exist_ok=False)
    files={k:write(d/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(d/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],evidence=refs,files=files,pins=headers)))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
