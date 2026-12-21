"""Paired task-level summaries of evolving edit libraries across three histories."""
from judge410 import setup,folder,evidence,ROOT,checks,sha,read,write,csvfile,dump,np,sys
from lessons410 import OUT
import csv
def rows(d):
    with d.open()as f:return list(csv.DictReader(f))
def verify(s,k):
    d=folder(s,k);h=read(d/'checked.json');z=read(d/'complete.json')
    a,source,q,fp=setup(s,k);prev=evidence(s,'all',int(k))
    assert h['source']==sha(d/'complete.json')and z['inputs']==fp
    assert prev.h==h['prior']and h['grader']==sha(ROOT/'src'/'judge410.py')and h['private']==checks(s,4)
    assert all(sha(d/p)==v for p,v in h['files'].items())
    seq=rows(d/'cases.csv');record=rows(d/'stages.csv')
    ids=[(l['uid'],l['db'])for l in seq]
    assert ids==list(zip(prev.p['uid'][0],prev.p['db'][0]))*3
    assert np.array_equal([int(l['step'])for l in seq],np.repeat([1,2,3],1244))
    t={f:np.array([int(l[f])for l in seq]).reshape(3,1244)for f in seq[0]if f not in ('step','uid','db')}
    assert np.array_equal(t['base'],prev.p['chosen'][1:])and np.array_equal(t['coverage'],prev.p['coverage'][1:])
    for f,v in t.items():
        assert np.array_equal(v.sum(1),[int(l[f])for l in record])
    for tag in ('current','frozen','newscore','newedits','actual','synthetic','top'):
        assert np.array_equal(t[tag+'_gain'],t[tag+'_chosen']-t['base'])
        assert np.array_equal(t[tag+'_gain'],t[tag+'_fix']-t[tag+'_harm'])
    return ids[:1244],record,t,sha(d/'checked.json')
def run(s):
    d=OUT/('summary410_'+s)
    ref=None;data=[];stats=[];proof={}
    for k in ('3841','3842','3843'):
        ids,rows0,t,h=verify(s,k)
        if ref is None:ref=ids
        assert ref==ids;data.append(t);stats.extend(rows0);proof[k]=h
    d.mkdir()
    csvfile(d/'stages.csv',stats)
    db=np.array([g for u,g in ref])
    x={}
    for f in t:
        z=np.mean([v[f]for v in data],0)
        for j in range(3):x[f+'_'+str(j+1)]=z[j]
        x[f+'_avg']=z.mean(0)
    out=dump(d,'means',db,np.ones(1244,bool),x)
    for f in ('base','current_gain','frozen_gain','newedits_gain','newscore_gain','current-frozen_chosen','interaction','current_access','current_fix','current_harm'):
        for t in ('3','avg'):
            print(s,f,t,*[round(100*out[f+'_'+t][k],4)for k in ('mean','low','high')])
    print('frozen',write(d/'complete.json',dict(inputs=proof,code={p:sha(ROOT/'src'/(p+'.py'))for p in
        ('repeat410stats','loopstats','querystats')},files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
