"""Common reproduction checks for fixed-panel experiments. No supervision passed back to the agents."""
from contrastpanel import ROOT,read,sha,write,replay,learn,panel,possibilities,METHODS,SEEDS,WAYS,VARS
from refreshscore import dump,checktruth,lookup,rate,csvfile
from overlap import decomp,contrasts,transition
from contrastgrade import save,diff
import sys,numpy as np,itertools,collections,math
def check(a):
    s,k=a.s,a.k
    assert not (a.d/'scores.json').exists()
    r=read(a.record);z=read(a.choice)
    assert z['data']==sha(a.record)and z['inputs']==r['inputs']==a.inputs
    again,f=replay(a)
    assert again==r and read(a.f)==dict(inputs=a.inputs,fp=f)
    plan=learn(a,r)
    assert set(z['panels'])==set(plan)
    for h,y in plan.items():
        b=z['panels'][h]
        assert b['choices']==y['choices']and b['keys']==y['keys']
        for l,g in y['fits'].items():
            if 'w'in g:assert np.allclose(g['w'],b['fits'][l]['w'],atol=.0001)
            else:assert b['fits'][l]==g
    print('reproduced',s,k,flush=True)
    ids=r['probe']+r['dev'];n=len(r['probe'])
    gold,old=lookup('7',4)
    y=[];eq=[];charge=[]
    for i,u in enumerate(ids):
        if i<n:
            act=r['old'][i]
            assert f[u][-1]==(old[u][act]if act>=0 else None)
        else:assert f[u][-1]is None
        y.append([int(gold[u]is not None and t is not None and t[gold[u][0]]==gold[u][1])for t in f[u]])
        eq.append(r['obs'][u]['eq'])
        docs=[a.body[t][u]for t in a.keys]
        charge.append([[v['inp'],v['out'],int(not v['eos']),int(v['sql']is not None),int(m[0]=='ok'),int(m[2]==0)]
            for v,m in zip(docs,r['obs'][u]['meta'])])
    y=np.asarray(y);eq=np.asarray(eq);charge=np.asarray(charge)
    assert np.array_equal(y[:n,-1],r['y'])and not y[n:,-1].any()
    y=y[:,:-1]
    joint=possibilities(eq[:n],r['y'])
    checktruth(joint,y[:n])
    db=np.array([a.w['work'][u]['db']for u in ids]);ix=np.arange(len(ids))
    dev=ix>=n
    assert len(set(db[dev]))==28 and set(db[:n]).isdisjoint(set(db[dev]))
    a.r=r;a.n=n;a.ids=ids;a.db=db;a.ix=ix;a.dev=dev;a.y=y;a.charge=charge
    a.eq=eq[:,:,:-1];a.joint=joint;a.plan=z['panels']
    a.col={k:j for j,k in enumerate(a.keys)};a.stats=[];a.fx={}
    for h,row in a.plan.items():
        b=panel(a,r,h)
        checktruth(b.t,y[:n,b.idx])
    return a
def panelout(a):
    for k,j in a.col.items():save(a,k,j,[j])
    tags={}
    for h,row in a.plan.items():
        cols=[a.col[t]for t in row['keys']]
        for key,dec in row['choices'].items():
            save(a,h+'_'+key,np.array(cols)[dec],cols)
        v,tag=h.rsplit('_',1);assert len(cols)==len(tag)
        tags[h]=decomp(a.y[:,cols],a.fx[h+'_set'],a.eq[:,0,cols],a.charge[:,cols,5],tag)
        tags[h].update({l:a.fx[h+'_'+l]for l in ('known','first','last','vote')})
        for name,i in [('prompt',0),('completion',1),('cut',2)]:tags[h][name]=a.charge[:,cols,i].sum(1)
    return tags
def finish(a,code,names):
    csvfile(a.d/'policies.csv',a.stats)
    csvfile(a.d/'cases.csv',[dict(uid=u,db=a.db[j],**{z:y[j]for z,y in a.fx.items()})for j,u in enumerate(a.ids)if a.dev[j]])
    result=dump(a.d,'groups',a.db,a.dev,a.fx)
    for h in names:
        z=result[h]
        print('comparison',a.s,a.k,h,*[round(100*z[t],3)for t in ('mean','low','high','equal')])
    files={p.name:sha(p)for p in [a.record,a.choice,a.f,*a.d.glob('*.csv')]}
    print('frozen',a.s,a.k,write(a.d/'scores.json',dict(files=files,code={p:sha(ROOT/'src'/(p+'.py'))for p in
        ('contrastgrade','contrastpanel','refreshscore','overlap','querystats','queryoracle','panelgrade',*code)})))
