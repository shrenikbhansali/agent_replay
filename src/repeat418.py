"""418. Align by task ID within each randomized stream. Include the prespecified flat comparator."""
from loopstats import *
def compare(s,tag,seeds,arms,pairs,info):
    vals={(arm,k):evidence(s,arm,k)for arm,k in itertools.product(arms,seeds)}
    base=next(iter(vals.values()))
    # Each seed permutes within block. Check original sequences within seed, and the entire sorted block across seeds.
    for v in vals.values():
        own=vals[arms[0],v.k]
        for key in ('uid','db','position','step'):assert np.array_equal(own.t[key],v.t[key])
        ranks=np.argsort(base.t['uid']);rank=np.argsort(v.t['uid'])
        for key in ('uid','db','step'):assert np.array_equal(base.t[key][ranks],v.t[key][rank])

        for key in ('uid','db'):
            assert np.array_equal(base.p[key],v.p[key])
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
        code={g:sha(ROOT/'src'/(g+'.py'))for g in ('repeat418','loopstats','querystats')},output={p.name:sha(p)for p in info.glob('*.csv')})))
def run(s,tag,*seeds):
    lib=streams
    if tag=='384':
        arms=lib.ARMS
        pairs=[('paired',v)for v in arms if v!='paired']+[('greedy','ordinary'),('all','greedy')]
    elif tag=='389':
        import paid
        arms=(*paid.ARMS,'paired','greedy','all','flat')
        pairs=[(f,g)for f,g in [('separate','nested'),('blend','nested'),('blend','separate'),('blend','paired'),
            ('blend','flat'),('blend','greedy'),('blend','all'),('separate','paired'),('nested','paired')]if f in arms and g in arms]
    else:raise ValueError(tag)
    info=OUT/f'pooled418_{tag}_{s}_{"_".join(seeds)}'
    info.mkdir(exist_ok=True)
    compare(s,tag,list(map(int,seeds)),arms,pairs,info)
if __name__=='__main__':run(*sys.argv[1:])
