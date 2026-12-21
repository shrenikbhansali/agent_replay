"""364. Check replay after freezing the harness policies. Only this step joins all reference evaluations."""
from retune import D,ROOT,read,sha,write,files,result,cell,make,observed,ALL,KEYS,VER,PANELS,trusted,public
from retune import rate,gap,fit,deploy,possibilities
from renew import fingerprints
from queryoracle import lookup
from querystats import dump,csvfile
from schoolscore import execute,partition
from schoolcheck import verified_archive
import numpy as np,sys,json,copy,collections,math,itertools
def dst(s):return D/f'results_{s}'
def frozen(s):
    tape=read(result(s))
    assert tape['files']=={p.name:sha(p)for p in files(s)}
    r=observed(s);w=public();body={v:trusted(s,v)for v in VER}
    for tag in PANELS:
        of=cell(s,tag,r,w,body)
        saved=tape['panels'][tag]
        assert of['choices']==saved['choices'] and of['coverage']==saved['coverage'] and of['bounds']==saved['bounds']
        for v in VER:
            for k,b in of['fits'][v].items():
                if 'w'in b:assert np.allclose(saved['fits'][v][k]['w'],b['w'],atol=1.e-4)
                else:assert b==saved['fits'][v][k]
    print('reproduced',s,flush=True)
    return tape,r,w,body
def evaluate(s,r,w,body):
    sealed=read(fingerprints(s))
    assert sealed['files']==r['files']
    n=len(r['probe'])
    _,x,_=verified_archive('7',4)
    q={v+k:{u:z['sql']for u,z in body[v]['records'][k].items()}for v in VER for k in ALL}
    assert list(q)==r['keys']==KEYS
    q['old']={u:None for u in r['dev']}
    for u,i in zip(r['probe'],r['old']):q['old'][u]=None if i<0 else x[w['work'][u]['actions'][i]]['sql']
    ids=r['probe']+r['dev']
    again,count=execute(dict(w,dev=ids),q)
    assert count==r['calls']
    t,f=lookup('7',4)
    ref=[];null=[]
    for j,u in enumerate(ids):
        meta,fp=zip(*(again[u][k]for k in q))
        assert list(fp)==sealed['signatures'][u]and [list(v)for v in meta]==r['obs'][u]['meta']
        assert partition(fp)==r['obs'][u]['eq']
        if j<n:
            c=r['old'][j]
            assert fp[-1]==(f[u][c]if c>=0 else None)
        ref.append([int(t[u]is not None and a is not None and t[u][1]==a[t[u][0]])for a in fp])
        null.append([int(a[2]==0)for a in meta])
    ref=np.array(ref);blank=np.asarray(null)
    assert np.array_equal(ref[:n,-1],r['y'])and not ref[n:,-1].any()
    # All bounds are checked jointly, including cross-weight statements.
    trial=possibilities([r['obs'][u]['eq']for u in r['probe']],r['y'])
    checktruth(trial,ref[:n,:-1])
    print('consistent',s,len(ref),ref.shape[1],flush=True)
    return ref[:,:-1],blank[:,:-1],trial
def checktruth(t,y):
    assert np.all(((t.h==y[:,None,:]).all(-1)&t.ok).any(axis=1))
    assert np.all(t.lo<=y)and np.all(t.hi>=y)
    assert np.all(t.diff>=y[:,:,None]-y[:,None,:])
def oraclepolicy(b,values):
    """Diagnostic. Give every current procedure its own new answer on calibration."""
    c=copy.copy(b);q=copy.copy(b.t)
    q.lo=q.hi=values[:b.n]
    q.null=(q.lo.sum(1)==0)
    q.allow=(q.eq==q.lo[:,None,None,:]).all(-1)
    c.t=q
    return {k:deploy(c,k,fit(c,k))for k in ('set','before','known')}
def metadata(s,ids,r,w,body):
    counts=[];n=len(r['probe']);x=np.zeros((len(ids),len(KEYS),5),int)
    for j,k in enumerate(KEYS):
        z=body[k[:-1]]['records'][k[-1]]
        for i,u in enumerate(ids):
            a=z[u]
            x[i,j]=[a['inp'],a['out'],1-int(a['eos']),int(a['sql']is not None),int(r['obs'][u]['meta'][j][0]=='ok')]
        for key,ix in [('dev',slice(n,None)),('probe',slice(0,n))]:
            costs=x[ix,j].sum(0)
            counts.append(dict(model=s,version=k[:-1],route=k[-1],part=key,requests=len(x[ix]),input=costs[0],
                output=costs[1],cut=costs[2],called=costs[3],valid=costs[4]))
    return x,counts
def grade(s):
    d=dst(s);d.mkdir(exist_ok=True)
    assert not(d/'scores.json').exists()
    tape,r,w,body=frozen(s)
    y,blank,joint=evaluate(s,r,w,body)
    ids=r['probe']+r['dev'];n=len(r['probe'])
    g=np.array([w['work'][u]['db']for u in ids])
    assert set(g[:n]).isdisjoint(set(g[n:]))
    charges,counts=metadata(s,ids,r,w,body)
    csvfile(d/'costs.csv',counts)
    score={k:y[:,j]for j,k in enumerate(KEYS)}
    stats=[];margins=[];evidence=[];fx={};case={};routed={}
    ix=np.arange(len(ids))
    def save(k,actions,allcols=None):
        ind=np.asarray(actions)
        value=y[ix,ind]
        if k in score:assert np.array_equal(score[k],value)
        score[k]=value;routed[k]=ind
        ask=charges[ix,ind]if allcols is None else charges[:,allcols].sum(1)
        inv=blank[ix,ind]
        L,U=rate(ind[:n],joint)
        assert np.all(L<=value[:n])and np.all(U>=value[:n])
        dev=slice(n,None);c=ask[dev].sum(0)
        bill=len(allcols)if allcols is not None else 1
        stats.append(dict(key=k,model=s,calls=bill,success=value[dev].sum(),rate=value[dev].mean(),
             nonempty=(value[dev]*(1-inv[dev])).sum(),lower=L.sum(),upper=U.sum(),
             known=(L==U).sum(),probe=value[:n].sum(),input=c[0],output=c[1],cut=c[2],executions=c[3],valid=c[4],
             **{q:int(sum(ind[dev]==j))for j,q in enumerate(KEYS)}))
        fx[k]=value
        return value
    def comp(key,l,r):
        assert key not in fx
        fx[key]=score[l]-score[r]
        if l in routed and r in routed:
            L,U=gap(routed[l][:n],routed[r][:n],joint)
            assert np.all(L<=fx[key][:n])and np.all(U>=fx[key][:n])
            margins.append(dict(contrast=key,n=n,low=L.sum(),high=U.sum(),observed=fx[key][:n].sum(),
                known=(L==U).sum(),different=(routed[l][:n]!=routed[r][:n]).sum(),strict_pos=(L>0).sum(),strict_neg=(U<0).sum(),
                possible_pos=(U>0).sum(),possible_neg=(L<0).sum()))
    for j,k in enumerate(KEYS):
        save(k,np.full(len(ids),j))
        a=joint.lo[:,j];b=joint.hi[:,j];valid=joint.valid[:,j];truth=y[:n,j]
        for level,mask in [('all',np.ones(n,bool)),('pass',joint.y==1),('fail',joint.y==0)]:
            evidence.append(dict(model=s,k=k,part=level,total=mask.sum(),valid=valid[mask].sum(),known=(a[mask]==b[mask]).sum(),
                known_valid=((a==b)&valid&mask).sum(),low=a[mask].sum(),high=b[mask].sum(),actual=truth[mask].sum(),
                unidentified_success=(truth*mask*(a!=b)).sum()))
    for v in VER:
        for k,l in [('M','D'),('M','X'),('G','D'),('X','D')]:comp(v+k+'-'+l,v+k,v+l)
    for k in ALL:comp('learning'+k,'adapt'+k,'base'+k)
    for l in ['D','X']:
        fx['interactionM'+l]=fx['adaptM-'+l]-fx['baseM-'+l]
    actionfile={}
    for tag in PANELS:
        block=tape['panels'][tag]
        for v in VER:
            b=make(s,v,tag,r,w,body)
            col=np.array(b.idx)
            success=y[:,col];checktruth(b.t,success[:n])
            st=tag+'_'+v+'_'
            score[st+'best']=fx[st+'best']=success.max(1)
            for origin in VER:
                method=block['choices'][v][origin]
                for k,arr in method.items():
                    one=k.startswith(('before','one_'))or k in ('count','rate')
                    key=st+origin+'_'+k
                    save(key,col[np.asarray(arr,int)],None if one else col)
                    if origin==v:
                        case[key]=routed[key];actionfile[key]=arr
            for k,z in oraclepolicy(b,success).items():
                save(st+'oracle_'+k,col[z],None if k=='before'else col)
                actionfile[st+'oracle_'+k]=z.tolist()
            other=VER[1-VER.index(v)]
            for k in method:
                fresh=st+v+'_'+k
                comp(st+'refresh_'+k,fresh,st+other+'_'+k)
                if k not in ('count','rate')and not k.startswith(('before','one_')):
                    comp(st+'vs_vote_'+k,fresh,st+v+'_vote')
                comp(st+'vs_D_'+k,fresh,v+'D')
            for k in ('before','set','known'):comp(st+'audit_'+k,st+'oracle_'+k,st+v+'_'+k)
            for l in ('positive','known','weak','set_pos','multi_robust','multi_safe'):
                comp(st+'set_vs_'+l,st+v+'_set',st+v+'_'+l)
            for method in ['set','before','vote','best']:
                key=st+v+'_'+method if method!='best'else st+method
                if tag!='DGMX':
                    parent='DGMX_'+key.split('_',1)[1]
                    comp(st+'full_minus_'+method,parent,key)
                if v=='adapt':
                    old=key.replace('_adapt_', '_base_').replace('_adapt_', '_base_')
                    comp(st+'gain_'+method,key,old)
                    fx[st+'new_'+method]=score[key]*(1-score[tag+'_base_best'])
                    fx[st+'lost_'+method]=(1-score[key])*score[tag+'_base_best']
            if tag=='DGM':
                comp(st+'Xfree_'+v,'DGMX_'+v+'_'+v+'_set',st+v+'_set')
    stat={z['key']:z for z in stats}
    assert len(stat)==len(stats)
    csvfile(d/'summary.csv',stats);csvfile(d/'evidence.csv',evidence);csvfile(d/'bounds.csv',margins)
    csvfile(d/'cases.csv',[dict(uid=u,db=g[j],**{k:int(z[j])for k,z in fx.items()})for j,u in enumerate(ids)if j>=n])
    mask=ix>=n
    summary=dump(d,'groups',g,mask,fx)
    for k in ['baseD','baseM','adaptD','adaptM','baseM-D','adaptM-D','interactionMD','interactionMX','learningD',
            'DGMX_adapt_best','DGMX_adapt_adapt_vote','DGMX_adapt_adapt_set','DGMX_adapt_refresh_set','DGMX_adapt_vs_vote_set',
            'DGMX_adapt_audit_set','DGMX_adapt_refresh_before','DGMX_adapt_refresh_known','DGMX_adapt_refresh_multi_robust']:
        z=summary[k]
        print('effect',s,k,*[round(z[t]*100,3)for t in ('mean','low','high','equal')],flush=True)
    write(d/'choices.json',actionfile)
    print('frozen',s,write(d/'scores.json',dict(policy=sha(result(s)),grader=sha(ROOT/'src'/'refreshscore.py'),
        data={p.name:sha(p)for p in [d/k for k in ('choices.json','summary.csv','cases.csv','costs.csv','groups.csv','bounds.csv','evidence.csv')]})))
if __name__=='__main__':grade(sys.argv[1])
