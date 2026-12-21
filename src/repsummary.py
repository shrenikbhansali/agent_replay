"""373. Average the three new seeds per question, then resample databases.
Keep the discovery seed strictly separate. All choices and intermediate replication grades sealed."""
from contrastgrade import ROOT,read,sha,write,csvfile,dump
from rep373 import OUT,SEEDS
from overlap import dst
import numpy as np,sys,csv,itertools
MAIN=('single','union','chosen')
PAIRS=('M-D','X-D','M-X')
def records(path):
    with path.open()as f:return list(csv.DictReader(f))
def readraw(d):
    rows=records(d/'cases.csv')
    idx=[(r['uid'],r['db'])for r in rows]
    tags=list(rows[0])[2:]
    assert len(idx)==1244==len(set(idx))and len(set(g for u,g in idx))==28
    A=np.array([[r[t]for t in tags]for r in rows],float)
    assert np.isfinite(A).all()
    return idx,tags,A
def inputs(s,k):
    d=OUT/f'panels_{s}_{k}'
    body=read(d/'scores.json')
    assert all(sha(d/f)==h for f,h in body['files'].items())
    assert all(sha(ROOT/'src'/(p+'.py'))==h for p,h in body['code'].items())
    idx,tags,A=readraw(d)
    G=records(d/'groups.csv')
    assert [r['contrast']for r in G]==tags
    assert np.allclose(A.mean(0),[float(r['mean'])for r in G])
    t={g:A[:,i]for i,g in enumerate(tags)}
    for group in ('DMX','DMG','DMXG'):
        for method in ['D','M','X',*PAIRS]:
            v=lambda field:t[group+'_'+method+'_'+field]
            assert np.allclose(v('single')*len(group),v('sum'))
            assert np.array_equal(v('union')-v('miss'),v('chosen'))
            assert np.array_equal(v('union')+v('duplicate'),v('sum'))
            if '-'in method:continue
            matrix=np.stack([t[method+'.'+key]for key in group])
            assert np.array_equal(matrix.max(0),v('union'))and np.array_equal(matrix.sum(0),v('sum'))
    return idx,tags,A,G,sha(d/'scores.json')
def extra(data):
    t=data.copy()
    # Separately count wins and losses when a panel changes. These add up exactly to the union delta.
    for h in ('DMX','DMG','DMXG'):
        for name in PAIRS:
            a,b=name.split('-')
            for q in ['union','chosen','nonempty']:
                m,n=[data[h+'_'+v+'_'+q]for v in (a,b)]
                g,l=m*(1-n),n*(1-m)
                t[h+'_'+name+'_'+q+'Gain']=g;t[h+'_'+name+'_'+q+'Loss']=l
                assert np.array_equal(g-l,data[h+'_'+name+'_'+q])
            t[h+'_'+name+'_no3']=sum(data[h+'_'+name+'_route'+k]for k in 'DM')*.5
            t[h+'_'+name+'_late']=data[h+'_'+name+'_union']-data[h+'_'+name+'_coverDM']
            t[h+'_'+name+'_bothDM']=2*t[h+'_'+name+'_no3']-data[h+'_'+name+'_coverDM']
            t[h+'_'+name+'_pickgain']=data[h+'_'+name+'_chosen']-data[h+'_'+name+'_single']
    return t
def show(out,z,group='DMX',detailed=True):
    metrics=['routeD','routeM','routeX','single','uniform2','union','duplicate','miss','chosen','coverDM',
       'valid','distinct','single_nonempty','nonempty','no3','bothDM','late','unionGain','unionLoss','chosenGain','chosenLoss']
    for p in PAIRS:
        for m in metrics if detailed and p=='M-D'else MAIN:
            h=group+'_'+p+'_'+m
            t=z[h]
            print('summary',out,h,*[round(100*t[k],4)for k in ('mean','low','high','equal')])
def summarize(sizes,d,keys):
    idx0=tags0=None;cache={};sources={};T=[];transition=[]
    for s in sizes:
        cov=dst(s)/'overlap373'
        obj=read(cov/'evidence.json')
        assert obj['parent']==sha(cov.parent/'scores.json')and obj['groups']==sha(cov/'groups.csv')
        sources[s+'_pilot']=sha(cov/'evidence.json')
        for r in records(cov/'groups.csv'):T.append(dict(size=s,seed=3631,**{**r,'contrast':'DMX_'+r['contrast']}))
        stacked=[]
        for k in keys:
            idx,tags,A,G,src=inputs(s,k)
            for r in G:T.append(dict(size=s,seed=k,**r))
            for rec in records(OUT/f'panels_{s}_{k}'/'transitions.csv'):transition.append(dict(size=s,seed=k,**rec))
            if idx0 is None:idx0=idx;tags0=tags
            assert idx0==idx and tags0==tags
            sources[s+'_'+str(k)]=src
            ext=extra({t:A[:,j]for j,t in enumerate(tags)})
            if not stacked:fields=list(ext)
            assert fields==list(ext)
            stacked.append(np.stack(list(ext.values())))
        cache[s]=np.mean(stacked,axis=0)
    csvfile(d/'perseed.csv',T)
    csvfile(d/'transitions.csv',transition)
    if '1'in cache and '7'in cache:cache['7v1']=cache['7']-cache['1']
    db=np.array([r[1]for r in idx0])
    for s,M in cache.items():
        z=dump(d,'effects_'+s,db,np.ones(len(db),bool),dict(zip(fields,M)))
        show(s,z,detailed=s!='7v1')
        for group in ['DMG','DMXG']:show(s,z,group,False)
    print('frozen',keys,write(d/'verified.json',dict(source=sources,seeds=keys,code=sha(ROOT/'src'/'repsummary.py'),
        files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':
    test=len(sys.argv)>1 and sys.argv[1]=='test'
    keys=SEEDS[:1]if test else SEEDS
    d=OUT/('test_first'if test else 'summary')
    d.mkdir(exist_ok=True)
    assert not (d/'verified.json').exists()
    summarize('17',d,keys)
