"""Score crossed weight, example and inventory choices on the same 120 familiar games."""
import sqlite3,sys,os,itertools,collections
import roll641 as sim
import score630 as course
from score630 import ROOT,Path,hx,sha,load,put,play,choose,write,trend,np,lib
from roll641 import apply
OUT=ROOT/'results/program/642'
def dest(a,mode):return OUT/a.m/a.fitted/mode
def resources(a,mode):
    if mode=='parse':
        obj,refs=sim.decisions(a);paths={}
    else:
        obj,paths,u=sim.checked(a)
        refs=dict(trajectories=u)
    baseline=choose.config(a.m,a.base,'syntax')
    control,past,_,meta,desc,refs['prior']=course.resources(mode,baseline)
    for arm,idx in obj['routes'].items():
        assert control['routes'][arm]==idx and control['examples'][arm]==obj['examples'][arm]
    refes={k:control[k]for k in ('msgs','examples')}
    refes['routes']=obj['routes']
    if paths:refes['trials']=control['trials']
    tables={'N':(refes,past)}
    for v,lines in obj['msgs'].items():
        tables[v]=(dict(msgs=lines,routes=obj['routes'],examples=obj['examples'],trials=obj['trials'][v]),paths)
        if paths:
            for site in set(past)&set(paths):assert past[site]==paths[site]
    return tables,meta,desc,refs
def cases(a,mode):
    tables,meta,desc,refs=resources(a,mode)
    rows=[]
    for v,(info,paths) in tables.items():
        for record in course.predictions(mode,info,paths,{}):
            x=course.evaluate(record,meta,desc);x.update(update=v)
            rows.append(x)
    return rows,refs
def differences(a,reg):
    loc=choose.name
    plain=loc(a.k,'J','0');near=loc(a.k,'J','L');diverse=loc(a.k,'J','U');early=loc(a.k,'E','0')
    match=[plain,near,diverse,early]
    if a.k==8:match.append(loc(32,'J','L'))
    for v in ['N']+[v+str(n)for v in apply.fit.CHOICES[a.series]for n in apply.fit.STEPS]:
        if v!='N':
            for arm in match:
                yield v+'-N@'+arm,reg[v,arm]-reg['N',arm]
        yield v+'@L-0',reg[v,near]-reg[v,plain]
        yield v+'@U-L',reg[v,diverse]-reg[v,near]
        yield v+'@J-E',reg[v,plain]-reg[v,early]
        if a.k==8:yield v+'@32-8',reg[v,match[-1]]-reg[v,near]
    pairs={'basic':['AB','AM','BM','LM','XM','LX'],'target':['RD','DU','RU','DF','RG','HS','HZ','HU','HR','HD'],
           'dose':['KM','YL','LM','YK']}
    for n in apply.fit.STEPS:
        for q,p in pairs[a.series]:
            first=q+str(n);second=p+str(n)
            diff={}
            for arm in match:
                diff[arm]=reg[first,arm]-reg[second,arm]
                yield first+'-'+second+'@'+arm,diff[arm]
            yield first+'-'+second+'@L-0',diff[near]-diff[plain]
def summarize(a,mode,rows):
    records={(x['update'],x['tag'],x['case']):x for x in rows}
    keys=list(dict.fromkeys((v,arm)for v,arm,q in records))
    all_ids=[z['key']for z in choose.public()]
    assert len(records)==len(rows)==120*len(keys)
    fields=course.DETAIL+(()if mode=='parse'else course.NATIVE)
    sm=[];effects=[]
    for group,subset in (('all','EAB'),('early','E'),('later','AB'),('A','A'),('B','B')):
        qids=[i for i in all_ids if records[(*keys[0],i)]['role']in subset]
        clusters=[records[(*keys[0],i)]['room']for i in qids]
        weights,drop=trend.plan(clusters,course.SEED)
        metrics=dict(group=group,n=len(qids),rooms=len(set(clusters)))
        table={}
        for v,arm in keys:
            mat=np.array([[records[v,arm,i][r]for r in fields]for i in qids])
            table[v,arm]=mat[:,fields.index('joint'if mode=='parse'else'win')]
            sm.append(dict(**metrics,update=v,tag=arm,**dict(zip(fields,map(int,mat.sum(0))))))
        tests=list(differences(a,table))
        labels=[k for k,w in tests]
        assert len(set(labels))==len(labels)
        X=np.array([w for k,w in tests]).T
        lo,hi=np.quantile(weights@X,[.025,.975],axis=0)
        leave=drop@X
        for i,label in enumerate(labels):
            effects.append(dict(**metrics,contrast=label,estimate=X[:,i].mean(),lo=lo[i],hi=hi[i],minimum=leave[:,i].min(),
                       maximum=leave[:,i].max(),up=int((X[:,i]>0).sum()),down=int((X[:,i]<0).sum())))
    return dict(summary=sm,effects=effects,cases=rows)
def ready(a,mode):
    d=dest(a,mode);p=d/'checked.json';z=load(p)
    assert z['args']==vars(a)and z['mode']==mode and z['code']==pins()
    assert all(sha(d/(k+'.csv'))==val for k,val in z['files'].items())
    return d,sha(p)
def pins():
    return {p.name:sha(p)for p in map(Path,[__file__,play.__file__,course.__file__,trend.__file__,choose.__file__,sim.__file__,apply.__file__])}
def run(mode,*args):
    assert mode in ('parse','fixed')
    a=apply.conf(*args);code=pins()
    rows,refs=cases(a,mode);tables=summarize(a,mode,rows)
    d=dest(a,mode);d.mkdir(parents=True,exist_ok=False)
    files={k:write(d/(k+'.csv'),r)for k,r in tables.items()}
    field='joint'if mode=='parse'else 'win'
    for group in ('all','later'):
        for c in '0L':
            q=choose.name(a.k,'J',c)
            z={r['update']:r[field]for r in tables['summary']if r['group']==group and r['tag']==q}
            print(group,c,z,flush=True)
    assert pins()==code
    print('verified',put(d/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],args=vars(a),mode=mode,files=files,refs=refs,code=code,resamples=trend.K)))
    ready(a,mode)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
