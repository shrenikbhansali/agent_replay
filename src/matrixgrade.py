"""368. Private reproduction, score acquisition, and independent exact judgment audits."""
from matrix368 import *
from refreshscore import checktruth,rate,gap,lookup,dump,csvfile,fingerprints
from auditcost import check,summary
def evaluate(s):
    d=dst(s)
    assert not (d/'scores.json').exists()
    p,f,t=names(s);plan=read(t);w=public();r=read(p)
    assert plan['files']==r['files']==hashes(s)and plan['seen']==sha(p)
    body=records(s)
    for tag in PANELS:
        c=cell(tag,r,w,body)
        z=plan['panels'][tag]
        assert c['coverage']==z['coverage']and c['bounds']==z['bounds']and c['choices']==z['choices']
        for k,item in c['fits'].items():
            if 'w'in item:assert np.allclose(item['w'],z['fits'][k]['w'],atol=1.e-4)
            else:assert item==z['fits'][k]
    repeat,fp=rerun(s,body)
    assert repeat==r and read(f)==dict(files=r['files'],fp=fp)
    print('matched',s,flush=True)
    ids=r['probe']+r['dev'];n=len(r['probe']);q=len(ids);R=np.arange(q)
    db=np.array([w['work'][u]['db']for u in ids]);dev=R>=n
    assert len(set(db[dev]))==28 and set(db[:n]).isdisjoint(set(db[dev]))
    # Private outcomes become available for the first time.
    ans,original=lookup('7',4)
    old=read(fingerprints(s))['signatures']
    y=[];cost=[];eq=[];k=len(KEYS)
    for i,u in enumerate(ids):
        a=fp[u]
        assert a[:6]+a[-1:]==[old[u][z]for z in [0,2,3,4,6,7,-1]]
        if i<n:
            c=r['old'][i]
            assert a[-1]==(original[u][c]if c>=0 else None)
        else:assert a[-1]is None
        y.append([int(ans[u]is not None and z is not None and z[ans[u][0]]==ans[u][1])for z in a])
        sts=r['obs'][u]['meta'];eq.append(r['obs'][u]['eq'])
        rec=[body[h][u]for h in KEYS]
        cost.append([[z['inp'],z['out'],int(not z['eos']),int(z['sql']is not None),
                      int(st[0]=='ok'),int(st[2]==0)]for z,st in zip(rec,sts)])
    y=np.array(y);cost=np.array(cost);joint=possibilities(eq[:n],r['y'])
    checktruth(joint,y[:n,:-1])
    assert np.array_equal(y[:n,-1],r['y'])and not y[n:,-1].any()
    fx={};stats=[];action={};bounds=[];comps={};I=np.eye(k,dtype=int)
    def save(key,idx,cols=None):
        idx=np.asarray(idx,int)
        assert key not in action and idx.shape==(q,)
        action[key]=idx
        z=fx[key]=y[R,idx]
        bill=cost[R,idx]if cols is None else cost[:,cols].sum(1)
        inputs,outputs,cut,executed,valid,_=bill[dev].sum(0)
        empty=cost[R,idx,5]
        lower,upper=rate(idx[:n],joint)
        assert np.all(lower<=z[:n])and np.all(upper>=z[:n])
        stats.append(dict(name=key,dev=z[dev].sum(),prop=z[dev].mean(),nonempty=(z[dev]*(1-empty[dev])).sum(),
            calibration=z[:n].sum(),minimum=lower.sum(),maximum=upper.sum(),known=(lower==upper).sum(),
            calls=1 if cols is None else len(cols),inputs=inputs,outputs=outputs,truncated=cut,sql=executed,valid=valid,
            **{h:int((idx[dev]==j).sum())for j,h in enumerate(KEYS)}))
    def comp(h,a,b):
        assert h not in fx
        z=fx[h]=fx[a]-fx[b]
        if a in action and b in action:
            x=action[a][:n];v=action[b][:n]
            l,u=gap(x,v,joint)
            assert np.all(l<=z[:n])and np.all(u>=z[:n])
            bounds.append(dict(name=h,changes=int((x!=v).sum()),lower=l.sum(),upper=u.sum(),real=z[:n].sum(),
                certain=(l==u).sum(),wins=(l>0).sum(),losses=(u<0).sum()))
    for j,key in enumerate(KEYS):save(key,np.full(q,j))
    for a in TRAIN:
        for u,v in [('M','D'),('X','D'),('M','X')]:comp(a+'.'+u+'-'+v,a+'.'+u,a+'.'+v)
    for a,b in [('M','D'),('M','X'),('X','D'),('DM','D'),('DM','M'),('D','U'),('M','U'),('X','U'),('DM','U')]:
        for c in list(DEPLOY)+['M-D','M-X','X-D']:
            comp(a+'-'+b+'.'+c,a+'.'+c,b+'.'+c)
    for a,b in [('M','D'),('X','D'),('M','X')]:
        comp('diag_'+a+b,a+'.'+a,b+'.'+b)
    for tag in PANELS:
        h=panel(tag,r,w,body);cols=np.asarray(h.idx)
        v=y[:,cols]
        checktruth(h.t,v[:n])
        fx[tag+'_ceiling']=v.max(1)
        for key,policy in plan['panels'][tag]['choices'].items():
            single=key.startswith(('one_','before'))or key in ('count','rate')
            save(tag+'_'+key,cols[np.asarray(policy)],None if single else cols)
        for key in ['vote','known','positive','weak','set_pos','count','multi_robust','multi_safe','before','ceiling']:
            comp(tag+'_set_vs_'+key,tag+'_set',tag+'_'+key)
    # All reference selectors, including the diagonal, must be materialized first.
    for tag in PANELS:
        for key in ('set','vote','before','ceiling','known','multi_robust'):
            comp(tag+'_'+key+'_vs_D',tag+'_'+key,'D.D')
            comp(tag+'_'+key+'_vs_M',tag+'_'+key,'M.M')
            if tag!='wD':comp(tag+'_'+key+'_vs_wD',tag+'_'+key,'wD_'+key)
            if tag not in ('diag','wD'):comp('diag_'+key+'_vs_'+tag,'diag_'+key,tag+'_'+key)
    # Define linear audits on the panel or choices already made. No new query reaches the selector.
    A={h:I[j]for j,h in enumerate(KEYS)}
    for a,b in [('M','D'),('M','X'),('X','D'),('DM','D')]:
        for c,e in [('M','D'),('M','X'),('X','D')]:
            h=a+'-'+b+'.'+c+'-'+e
            comps[h]=(A[a+'.'+c]-A[a+'.'+e]-A[b+'.'+c]+A[b+'.'+e])[None,:]
            assert np.array_equal((y[:,:k]@comps[h].T)[:,0],fx[h])
    comps['joint']=np.vstack([comps['M-D.M-D'],comps['M-D.M-X']])
    comps['six']=np.stack([A[a+'.'+b]for a in ('D','M')for b in DEPLOY])
    comps['four']=np.stack([A[a+'.'+b]for a in ('D','M')for b in ('D','M')])
    comps['all']=I
    comps['all_interactions']=np.stack([A[a+'.'+b]-A[a+'.D']-A['U.'+b]+A['U.D']for a in TRAIN[1:]for b in ('M','X')])
    audits=collections.defaultdict(list)
    for i,u in enumerate(ids):
        T={a:I[action[a][i]]for a in ('diag_set','wM_set','wD_set','diag_vote','wM_vote','wD_vote')}
        tests={**comps,'diag_vs_prompt':(T['diag_set']-T['wD_set'])[None,:],
            'choices':np.stack(list(T.values())),
            'cross':(T['wM_set']-T['wD_set']-T['wM_vote']+T['wD_vote'])[None,:]}
        for tag,C in tests.items():audits[tag].append(check(eq[i],y[i],C,i<n))
    tables=[summary(z[part],name,h)for name,part in [('probe',slice(0,n)),('dev',slice(n,None))]for h,z in audits.items()]
    csvfile(d/'audits.csv',tables)
    csvfile(d/'summary.csv',stats);csvfile(d/'bounds.csv',bounds)
    csvfile(d/'cases.csv',[dict(uid=u,db=db[i],**{h:int(z[i])for h,z in fx.items()})for i,u in enumerate(ids)if dev[i]])
    groups=dump(d,'groups',db,dev,fx)
    for h in ['D.D','D.M','M.D','M.M','X.X','DM.D','DM.M','M-D.M-D','M-D.M-X','M-X.M-X','X-D.X-D','diag_MD',
            'diag_MX','wD_set','wM_set','diag_set','diag_set_vs_wD','wM_set_vs_wD','diag_set_vs_vote','wM_set_vs_vote']:
        print('effect',s,h,*[round(groups[h][t]*100,2)for t in ('mean','low','high','equal')],flush=True)
    files={a.name:sha(a)for a in [p,f,t]+[d/(a+'.csv')for a in ['audits','summary','bounds','cases','groups']]}
    print('frozen',s,write(d/'scores.json',dict(data=files,code={a:sha(ROOT/'src'/(a+'.py'))for a in
        ['matrixgrade','matrix368','auditcost','labelprice','refreshscore','querystats','queryoracle']})))
if __name__=='__main__':evaluate(sys.argv[1])
