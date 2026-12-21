"""370. How recent weights and memory change errors on a matched set of approved tasks."""
from exercisecheck import alias,frozen,manifest,ROOT,sha,read,write
from siblingcheck import frozen as sibling,manifest as alt,OUT
from drafts import public
from querystats import dump,csvfile
from pathlib import Path
import itertools,numpy as np
def run(s):
    w=public()
    x=frozen(s);y=sibling(s)
    ids=sorted(y['held'])
    db=np.array([w['work'][u]['db']for u in ids])
    assert len(set(db))==111
    values={};records=[];table=[];tags={};diff={}
    for obj in [x,y]:
        for j,k in enumerate(obj['keys']):
            v=[alias(obj['obs'][u]['eq'],j)for u in ids]
            tags[k]=np.array(v)
            stats={t:(tags[k]==t).astype(int)for t in ['approved','invalid','ambiguous','wrong']}
            assert all(len(z)==2271 for z in stats.values())
            assert np.array_equal(sum(stats.values()),np.ones(len(v)))
            reported=obj['summary']['archive'][k] if obj is x else obj['summary'][k]
            assert all(reported.get(t,0)==n.sum()for t,n in stats.items())
            stats['fail']=stats['invalid']+stats['wrong']
            values[k]=stats
            table.append(dict(model=s,key=k,**{a:int(b.sum())for a,b in stats.items()}))
    for k,z in values.items():
        for t,m in z.items():diff[k+'_'+t]=m
    for a,b in [('in','out'),('adapt','out'),('adapt','base')]:
        for g in 'DM':
            for t in stats:
                diff[a+'-'+b+g+'_'+t]=values[a+g][t]-values[b+g][t]
        for t in stats:
            diff[a+'-'+b+'MxD_'+t]=diff[a+'-'+b+'M_'+t]-diff[a+'-'+b+'D_'+t]
        for g in 'DM':
            # Even choosing the least favorable handling of each order-ambiguous case.
            diff[a+'-'+b+g+'_least']=values[a+g]['approved']-values[b+g]['approved']-values[b+g]['ambiguous']
            diff[a+'-'+b+g+'_most']=values[a+g]['approved']+values[a+g]['ambiguous']-values[b+g]['approved']
    for i,u in enumerate(ids):
        records.append(dict(uid=u,db=db[i],fold=y['held'][u],**{t:v[i]for t,v in tags.items()}))
    k=OUT/('effects_'+s);k.mkdir(exist_ok=True)
    assert not(k/'summary.json').exists()
    g=dump(k,'groups',db,np.ones(len(ids),bool),diff)
    for c in ['in-outD_approved','in-outD_invalid','in-outD_wrong','in-outD_least','in-outM_approved',
       'in-outM_least','in-outMxD_approved','adapt-outD_approved']:
        print('estimate',s,c,*[round(g[c][q]*100,2)for q in ('mean','low','high')])
    csvfile(k/'counts.csv',table);csvfile(k/'cases.csv',records)
    print('sealed',s,write(k/'summary.json',dict(source={p.name:sha(p)for p in [manifest(s),alt(s),ROOT/'src'/'foldinsight.py']},
         data={q.name:sha(q)for q in k.glob('*.csv')})))
if __name__=='__main__':run('1');run('7')
