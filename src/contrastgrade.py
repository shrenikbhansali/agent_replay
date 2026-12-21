"""374. Private reproduction and grading for 372 and 373. No supervision passed back to the agents."""
from contrastpanel import ROOT,setup,read,sha,write,replay,learn,panel,possibilities,METHODS,SEEDS,WAYS,VARS
from refreshscore import dump,checktruth,lookup,rate,csvfile
from overlap import decomp,contrasts,transition
import sys,numpy as np,itertools,collections,math
def check(s,k):
    a=setup(s,k)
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
def save(a,key,idx,cols):
    assert key not in a.fx
    ind=np.broadcast_to(np.asarray(idx,dtype=int),(len(a.ix),))
    assert np.isin(ind,cols).all()
    y=a.fx[key]=a.y[a.ix,ind]
    n=a.n;test=a.dev
    lower,upper=rate(ind[:n],a.joint)
    assert np.all(lower<=y[:n])and np.all(upper>=y[:n])
    c=a.charge[:,cols]
    access=c[test].sum(axis=(0,1))
    a.stats.append(dict(name=key,dev=y[test].sum(),nonempty=(y*(1-a.charge[a.ix,ind,5]))[test].sum(),
       rate=y[test].mean(),cal=y[:n].sum(),minimum=lower.sum(),maximum=upper.sum(),known=(lower==upper).sum(),
       calls=len(cols),input=access[0],output=access[1],cut=access[2],sql=access[3],valid=access[4],
       **{k:int((ind[test]==j).sum())for k,j in a.col.items()}))
    return y
def diff(a,h,u,v):
    assert h not in a.fx
    a.fx[h]=a.fx[u]-a.fx[v]
def repair(a):
    assert a.k=='372'
    for g in 'DMG':save(a,g,a.col[g],[a.col[g]])
    for h,rec in a.plan.items():
        g,k=h.split('_')
        cols=[a.col[t]for t in rec['keys']]
        i,j=cols;f=a.fx
        assert g==rec['keys'][0]
        y=save(a,h+'_next',j,cols)
        for t,act in rec['choices'].items():
            save(a,h+'_'+t,np.asarray(cols)[act],cols)
        x=f[g]
        f[h+'_union']=np.maximum(x,y)
        f[h+'_recover']=(1-x)*y
        f[h+'_break']=x*(1-y)
        f[h+'_both']=x*y
        f[h+'_neither']=(1-x)*(1-y)
        f[h+'_valid']=a.charge[:,j,4]
        f[h+'_nonempty']=y*(1-a.charge[:,j,5])
        f[h+'_invalid_recovered']=y*(1-a.charge[:,i,4])
        f[h+'_valid_recovered']=y*(1-x)*a.charge[:,i,4]
        f[h+'_edits']=np.array([int(a.body[rec['keys'][0]][u]['sql']!=a.body[rec['keys'][1]][u]['sql'])for u in a.ids])
        f[h+'_same']=((a.eq[:,0,i]>=0)&(a.eq[:,0,i]==a.eq[:,0,j])).astype(int)
        f[h+'_takes']=np.array(rec['choices']['set'],int)
        f[h+'_miss']=f[h+'_union']-f[h+'_set']
        assert np.all(f[h+'_miss']>=0)
        for method in ('next','set','last','first','known','union'):
            diff(a,h+'_'+method+'_vs_initial',h+'_'+method,g)
        for method in ('next','last','first','known'):
            diff(a,h+'_set_vs_'+method,h+'_set',h+'_'+method)
    for g in 'DM':
        for u,v in itertools.permutations(list(METHODS)+['G','other'],2):
            if u not in ('out','adapt')and (u,v)not in [('in','base'),('base','blank'),('live','raw')]:continue
            for key in ('next','recover','break','first','last','set','known','valid','union','miss','nonempty','edits','same'):
                diff(a,g+'_'+u+'-'+v+'_'+key,g+'_'+u+'_'+key,g+'_'+v+'_'+key)
    for h in list(METHODS)+['G','other','out-in','adapt-base','out-blank']:
        for method in ('next','recover','break','set','known','first','union'):
            diff(a,'M-D_'+h+'_'+method,'M_'+h+'_'+method,'D_'+h+'_'+method)
    for g in 'DM':
        assert np.array_equal(a.fx[g+'_G_next'],a.fx['G'])
        assert np.array_equal(a.fx[g+'_other_next'],a.fx['M'if g=='D'else'D'])
    return ['D','M']+[g+'_'+h+'_'+k for g in 'DM'for h in ('blank','raw','live','base','adapt','in','out','G','other','out-in')for k in ('next','set')]+[
        'D_out-in_recover','D_out-in_break','M-D_out-in_next','D_out-blank_set','D_out-G_set','D_out-other_set']
def replication(a):
    assert int(a.k)in SEEDS
    pairs=[('M','D'),('X','D'),('M','X')]
    for k,j in a.col.items():save(a,k,j,[j])
    for h,row in a.plan.items():
        cols=[a.col[t]for t in row['keys']]
        for key,dec in row['choices'].items():
            save(a,h+'_'+key,np.array(cols)[dec],cols)
    maps={}
    for tag in ('DMX','DMG','DMXG'):
        table={}
        for v in VARS:
            keys=[a.col[v+'.'+g]for g in tag]
            h=v+'_'+tag
            y=a.y[:,keys]
            value=a.fx[h+'_set']
            eq=a.eq[:,0,keys]
            part=decomp(y,value,eq,a.charge[:,keys,5],tag)
            part.update({l:a.fx[h+'_'+l]for l in ('known','first','vote')})
            table[v]=part
        maps[tag]=table
        z=contrasts(a.s,table,pairs)
        a.fx.update({tag+'_'+k:v for k,v in z.items()})
    t=maps['DMX']
    for v in VARS:
        for l,r in [('M','D'),('M','X'),('X','D')]:
            diff(a,v+'.'+l+'-'+r,v+'.'+l,v+'.'+r)
    for u,v in pairs:
        for tag in ['M-D','M-X','X-D']:
            diff(a,u+'-'+v+'.'+tag,u+'.'+tag,v+'.'+tag)
    a.tables=[]
    for u,v in pairs:
        tr=transition(t[v]['sum'][a.dev],t[u]['sum'][a.dev])
        print('transition',a.s,a.k,v,u,tr.tolist())
        for j,r in enumerate(tr):a.tables.append(dict(before=v,after=u,num=j,**{str(i):int(h)for i,h in enumerate(r)}))
    csvfile(a.d/'transitions.csv',a.tables)
    return ['DMX_M-D_'+z for z in ('routeD','routeM','routeX','single','uniform2','union','duplicate','miss','chosen','coverDM',
        'valid','distinct','single_nonempty','nonempty')]+['DMX_X-D_'+z for z in ('single','union','chosen')]+[
        'DMXG_M-D_union','DMG_M-D_union','M-D.M-D','M-D.M-X']
def grade(s,k):
    a=check(s,k)
    names=repair(a)if a.k=='372'else replication(a)
    csvfile(a.d/'policies.csv',a.stats)
    csvfile(a.d/'cases.csv',[dict(uid=u,db=a.db[j],**{z:y[j]for z,y in a.fx.items()})for j,u in enumerate(a.ids)if a.dev[j]])
    result=dump(a.d,'groups',a.db,a.dev,a.fx)
    for h in names:
        z=result[h]
        print('comparison',s,k,h,*[round(100*z[t],3)for t in ('mean','low','high','equal')])
    files={p.name:sha(p)for p in [a.record,a.choice,a.f,*a.d.glob('*.csv')]}
    print('frozen',s,k,write(a.d/'scores.json',dict(files=files,code={p:sha(ROOT/'src'/(p+'.py'))for p in
         ('contrastgrade','contrastpanel','refreshscore','overlap','querystats','queryoracle')})))
if __name__=='__main__':grade(*sys.argv[1:])
