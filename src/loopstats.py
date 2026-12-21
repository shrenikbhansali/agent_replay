"""388. Paired summaries across multiple sequential training trajectories.
This script runs after all corresponding replays and grade jobs finish."""
import streamaudit,streams
from streams import OUT,ROOT,NS,read,write,sha
from querystats import csvfile,dump
import csv,sys,numpy as np,collections,itertools
def evidence(s,arm,seed):
    lib=streamaudit;grade='streameval'
    if arm not in streams.ARMS:
        import paidaudit as lib
        grade='paideval'
    a=lib.args(s,arm,seed)
    d=lib.dest(a)
    h=read(d/'scores.json')
    assert h['source']==sha(lib.seal(a))and h['code']==sha(ROOT/'src'/(grade+'.py'))
    assert all(sha(d/t)==v for t,v in h['files'].items())
    b=read(lib.seal(a));assert b['bound']==lib.manifest(a)
    def table(key):
        with open(d/(key+'.csv'))as f:r=list(csv.DictReader(f))
        return {k:np.asarray([x[k]for x in r],str if k in ('uid','db')else float)for k in r[0]}
    panels=table('cases');tr=table('stream')
    assert np.array_equal(panels['step'],np.repeat(np.arange(4),1244))
    assert np.array_equal(tr['step'],np.repeat(np.arange(1,4),1437))
    assert len(set(tr['uid']))==4311 and len(set(panels['db']))==28
    assert not(set(tr['db'])&set(panels['db']))
    assert len(set(panels['uid']))==1244 and all(np.array_equal(panels['uid'][:1244],q)for q in np.split(panels['uid'],4))
    for k in ('stages','service'):
        fields=table(k)
        y=panels if k=='stages'else tr
        for j,t in enumerate(fields['step']):
            at=y['step']==t
            for col in y.keys()-{'uid','db','position','step'}:
                assert np.isclose(y[col][at].sum(),fields[col][j])
    def conv(z):return {k:q.reshape(-1,1244)for k,q in z.items()}
    tr.update(broke=(1-tr['served'])*tr['chosen'],fixed=tr['served']*(1-tr['chosen']),exclusive=tr['Mstore']-tr['shared'])
    assert (tr['broke']+tr['fixed']<=tr['disagree']).all()
    return NS(s=s,arm=arm,k=seed,p=conv(panels),t=tr,a=b['stages'],h=sha(d/'scores.json'))
def summarize(vals,info):
    r=[];q=[];eff=[]
    for v in vals.values():
        key=dict(s=v.s,arm=v.arm,seed=v.k)
        for j in range(4):
            r.append(dict(**key,step=j,n=1244,**{k:a[j].mean()for k,a in v.p.items()if k not in ('uid','db','step')}))
        for j in [1,2,3,0]:
            mask=v.t['step']>0 if j==0 else v.t['step']==j
            q.append(dict(**key,step=j,n=int(mask.sum()),**{k:a[mask].sum()for k,a in v.t.items()if k not in ('uid','db','step','position')}))
        eff.append(dict(**key,seconds=v.a[-1]['time'],**{k:sum(x[k]for x in v.a)for k in
            ('steps','train_in','train_out','eval_in','eval_out','actions','committed','W','M','H')}))
    for p,t in [('stages',r),('service',q),('compute',eff)]:csvfile(info/(p+'.csv'),t)
def compare(s,tag,seeds,arms,pairs,info):
    vals={(arm,k):evidence(s,arm,k)for arm,k in itertools.product(arms,seeds)}
    base=next(iter(vals.values()))
    for v in vals.values():
        for key in ('uid','db'):
            assert np.array_equal(base.p[key],v.p[key])and np.array_equal(base.t[key],v.t[key])
        for key in base.p:assert np.array_equal(base.p[key][0],v.p[key][0])
    summarize(vals,info)
    fx={};db=base.p['db'][0]
    metrics=('chosen','single','coverage','D','G','M','miss','duplicate','memory_only','direct_only','vote','overvote','input','output')
    def get(arm,key):
        return np.mean([vals[arm,k].p[key]for k in seeds],axis=0)
    for k in metrics:
        for arm in arms:
            x=get(arm,k)
            for j in (0,1,2,3):fx[f'{arm}_{k}_{j}']=x[j]
            if k in ('chosen','single','coverage'):fx[arm+'_'+k+'_change']=x[3]-x[0]
        for left,right in pairs:
            x=get(left,k)-get(right,k)
            for j in (1,2,3):fx[f'{left}-{right}_{k}_{j}']=x[j]
            fx[f'{left}-{right}_{k}_avg']=x[1:].mean(0)
    tab=dump(info,'dev',db,np.ones(len(db),bool),fx)
    for arm in arms:
        v=[vals[arm,k].t for k in seeds]
        print('arm',s,arm,'chosen',*[round(z*100,2)for z in get(arm,'chosen').mean(1)],
            'mean service totals',*[(key,round(np.mean([a[key].sum()for a in v]),2))for key in
            ('served','chosen','raw','improvement','expected_gain','redirect','fixed','broke','W','Mstore','exclusive','H')])
    for u,v in pairs:
        for j in (3,'avg'):
            val=tab[f'{u}-{v}_chosen_{j}']
            indiv=[round(100*(vals[u,k].p['chosen'][j]-vals[v,k].p['chosen'][j]).mean(),2)for k in seeds]if j==3 else []
            print('chosen',s,u,v,j,*(round(val[t]*100,2)for t in ('mean','equal','low','high')),indiv)
    print('frozen',s,tag,seeds,write(info/'summary.json',dict(inputs={f'{a}_{k}':v.h for (a,k),v in vals.items()},
        code=sha(ROOT/'src'/'loopstats.py'),output={p.name:sha(p)for p in info.glob('*.csv')})))
def run(s,tag,*seeds):
    lib=streams
    if tag=='384':
        arms=lib.ARMS
        pairs=[('paired',v)for v in arms if v!='paired']+[('greedy','ordinary'),('all','greedy')]
    elif tag=='389':
        import paid
        arms=(*paid.ARMS,'paired','greedy','all')
        pairs=[(f,g)for f,g in [('separate','nested'),('blend','nested'),('blend','separate'),('blend','paired'),
            ('blend','greedy'),('blend','all'),('separate','paired'),('nested','paired')]if f in arms and g in arms]
    else:raise ValueError(tag)
    info=OUT/f'stats_{tag}_{s}_{"_".join(seeds)}'
    info.mkdir(exist_ok=True)
    compare(s,tag,list(map(int,seeds)),arms,pairs,info)
if __name__=='__main__':run(*sys.argv[1:])
