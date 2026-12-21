"""374. Compare changing proposal panels with past decisions only. This stage seals all choices."""
from retune import (ROOT,trusted,public,read,write,sha,possibilities,qinfo,basic,rules,fit,deploy,NS)
from renew import observed,datafile,source,verified_archive,execute,partition
import repcheck,fixcheck
from rep373 import SEEDS,WAYS,VARS
from fixform import METHODS
from pathlib import Path
import sys,numpy as np,collections
TRAINERS=('set','known')
def setup(s,k):
    v=int(k)
    if v==372:
        m=fixcheck;d=m.OUT/f'panels_{s}'
        module=m.manifest(s);a=m.verified(s)
        body={g:y for g,y in trusted(s,'adapt')['records'].items()if g in 'DMG'}
        body.update(a['records'])
        def get(g,z):
            if z=='blank':return 'blank.blank'
            if z=='other':return 'M'if g=='D'else'D'
            if z=='G':return 'G'
            return g+'.'+z
        panels={g+'_'+z:[g,get(g,z)]for g in 'DM'for z in list(METHODS)+['G','other']}
        dep={g+'.'+z for g in 'DM'for z in METHODS if z!='blank'}
    else:
        assert v in SEEDS
        m=repcheck;d=m.OUT/f'panels_{s}_{k}'
        module=m.manifest(s,v);a=m.verified(s,v)
        body=a['records']
        panels={v+'_'+g:[v+'.'+z for z in g]for v in VARS for g in ('DMX','DMG','DMXG')}
        dep=set()
    plan=source(s)+[module,datafile(s),ROOT/'notes'/'374_select_pre.md']+[ROOT/'src'/(p+'.py')for p in
        ('contrastpanel','retune','versiontests','querybasis','graph_tasks','fixcheck','repcheck','panelverify')]
    return NS(s=s,k=str(k),d=d,body=body,keys=list(body),panels=panels,dep=dep,w=public(),
        inputs={p.name:sha(p)for p in plan},record=d/'public.json',f=d/'sealed.json',choice=d/'policy.json')
def replay(a):
    r=observed(a.s);w,x,o=verified_archive('7',4)
    assert w['stream']==a.w['stream']and w['dev']==a.w['dev']
    ids=r['probe']+r['dev']
    assert set(a.keys)==set(a.body)
    q={k:{u:z['sql']for u,z in y.items()}for k,y in a.body.items()}
    q['old']={u:x[w['work'][u]['actions'][j]]['sql']if j>=0 else None for u,j in zip(r['probe'],r['old'])}
    q['old'].update({u:None for u in r['dev']})
    assert all(set(y)==set(ids)for y in q.values())
    z,n=execute(dict(w,dev=ids),q)
    rec={};f={}
    for u in ids:
        m,b=zip(*(z[u][k]for k in q))
        e=partition(b)
        rec[u]=dict(meta=[list(x)for x in m],eq=e)
        f[u]=list(b)
        if a.k=='372':
            idx=[r['keys'].index('adapt'+t)for t in 'DMG']+[-1]
            cols=[a.keys.index(t)for t in 'DMG']+[-1]
            assert [rec[u]['meta'][j]for j in cols]==[r['obs'][u]['meta'][j]for j in idx]
            for raw,obs in zip(e,r['obs'][u]['eq']):
                l=np.asarray(raw)[cols];h=np.asarray(obs)[idx]
                assert np.array_equal(l[:,None]==l[None,:],h[:,None]==h[None,:])
    print('executed',a.s,a.k,n,len(ids),flush=True)
    return dict(**{k:r[k]for k in ('probe','dev','old','y')},obs=rec,calls=n,keys=a.keys,inputs=a.inputs),f
def panel(a,r,key):
    group=a.panels[key];idx=[a.keys.index(k)for k in group];m=len(idx)
    ids=r['probe']+r['dev'];n=len(r['probe'])
    g=np.array([r['obs'][u]['eq']for u in ids])[:,:,idx+[-1]]
    valid=g[:,0,:m]>=0
    eq=(g[:,:,:m,None]==g[:,:,None,:m])&valid[:,None,:,None]
    t=possibilities(g[:n],r['y'])
    assert np.array_equal(t.eq,eq[:n])and np.array_equal(t.valid,valid[:n])
    f=[];rows=[];ii=[];jj=[]
    dep=[k in a.dep for k in group]
    for i,u in enumerate(ids):
        q=qinfo(a.w['work'][u]['q']);f.append(basic(q,m))
        loc=g[i,:,:m].tolist()
        for j,k in enumerate(group):
            z=a.body[k][u];st=r['obs'][u]['meta'][idx[j]]
            assert valid[i,j]==(st[0]=='ok')
            if valid[i,j]:
                rows.append(rules(q,z['sql'],j,st,loc,z,dep))
                ii.append(i);jj.append(j)
    x=np.stack(f);v=np.stack(rows)
    z=np.zeros((len(ids),m,v.shape[1]));z[ii,jj]=v*.25
    return NS(x=x,z=np.concatenate([x,z],2),t=t,valid=valid,eq=eq,n=n,g=g,tag=tuple(group),v=key,idx=idx)
def learn(a,r):
    result={}
    for h,ks in a.panels.items():
        b=panel(a,r,h);m=len(ks)
        fits={k:fit(b,k)for k in TRAINERS}
        seq=''.join(map(str,range(m)))
        fits.update(vote=dict(rule='vote'+seq),first=dict(rule='first'+seq),last=dict(rule='first'+seq[::-1]))
        c={k:deploy(b,k,v).tolist()for k,v in fits.items()}
        if m==2:assert c['vote']==c['first']
        result[h]=dict(fits=fits,choices=c,keys=ks)
        print('saved',h,len(c),flush=True)
    return result
def run(s,k):
    a=setup(s,k)
    a.d.mkdir(exist_ok=True)
    assert not any(p.exists()for p in (a.record,a.f,a.choice))
    r,f=replay(a)
    print('sealed',write(a.record,r),write(a.f,dict(inputs=a.inputs,fp=f)),flush=True)
    z=learn(a,r)
    print('frozen',s,k,write(a.choice,dict(inputs=a.inputs,data=sha(a.record),panels=z)))
if __name__=='__main__':run(*sys.argv[1:])
