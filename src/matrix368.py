"""368. Cross weight and context interventions. Public layer with only the past 7B commitment."""
from retune import (D,ROOT,observed,read,write,sha,datafile,trusted,public,possibilities,qinfo,basic,rules,
    NS,METHODS,fit,additions,deploy)
from renew import source,execute,partition,verified_archive,verified
from contextcheck import checked,manifest,VARS,TYPES
import sys,itertools,collections,time,numpy as np
TRAIN=('U','D','M','X','DM')
DEPLOY=tuple(TYPES)
WEIGHTS=('D','M','X')
KEYS=[a+'.'+b for a in TRAIN for b in DEPLOY]
PANELS={**{'w'+a:[a+'.'+b for b in DEPLOY]for a in TRAIN},
    **{'p'+b:[a+'.'+b for a in WEIGHTS]for b in DEPLOY},'diag':[a+'.'+a for a in WEIGHTS]}
def dst(s):return D/f'matrix368_{s}'
def names(s):
    d=dst(s)
    return d/'observed.json',d/'seal.json',d/'selection.json'
def files(s):
    return source(s)+[datafile(s)]+[manifest(s,v)for v in VARS]+[ROOT/'notes'/f'{n}.md'for n in ('366_prompt_pre','368_matrix_pre')]+[
        ROOT/'src'/f'{k}.py' for k in ('contextcheck','retune','versiontests','querybasis','matrix368')]
def hashes(s):return {p.name:sha(p)for p in files(s)}
def records(s):
    body={k:trusted(s,v)for k,v in [('U','base'),('D','adapt')]}
    body.update({k:checked(s,k)for k in VARS})
    return {k:body[a]['records'][b]for k in KEYS for a,b in [k.split('.')]}
def rerun(s,body):
    r=observed(s)
    w,x,o=verified_archive('7',4)
    queries={k:{u:z['sql']for u,z in a.items()}for k,a in body.items()}
    queries['old']={u:x[w['work'][u]['actions'][i]]['sql']if i>=0 else None for u,i in zip(r['probe'],r['old'])}
    queries['old'].update({u:None for u in r['dev']})
    ids=r['probe']+r['dev']
    assert all(set(q)==set(ids)for q in queries.values())
    runs,n=execute(dict(w,dev=ids),queries)
    print('executed',s,n,len(runs),flush=True)
    new={};fp={}
    both={k:('base'if a=='U'else'adapt')+b for k in KEYS for a,b in [k.split('.')]if a in ('U','D')}
    for u in ids:
        meta,sig=zip(*(runs[u][k]for k in queries))
        fp[u]=list(sig)
        e=partition(sig)
        new[u]=dict(meta=[list(x)for x in meta],eq=e)
        joint=[KEYS.index(k)for k in both]+[-1]
        old=[r['keys'].index(k)for k in both.values()]+[-1]
        assert [new[u]['meta'][i]for i in joint]==[r['obs'][u]['meta'][i]for i in old],u
        check=lambda g,h:np.array(g)[:,h,None]==np.array(g)[:,None,h]
        assert np.array_equal(check(e,joint),check(r['obs'][u]['eq'],old)),u
    return dict(**{k:r[k]for k in ('probe','dev','old','y')},keys=KEYS,obs=new,calls=n,files=hashes(s)),fp
def panel(tag,r,w,body):
    keys=PANELS[tag];idx=[KEYS.index(k)for k in keys];m=len(idx)
    ids=r['probe']+r['dev'];n=len(r['probe'])
    g=np.array([r['obs'][u]['eq']for u in ids])[:,:,idx+[-1]]
    valid=g[:,0,:m]>=0
    eq=(g[:,:,:m,None]==g[:,:,None,:m])&valid[:,None,:,None]
    t=possibilities(g[:n],r['y'])
    assert np.array_equal(t.eq,eq[:n])and np.array_equal(t.valid,valid[:n])
    f=[];rows=[];coords=[]
    for i,u in enumerate(ids):
        q=qinfo(w['work'][u]['q'])
        f.append(basic(q,m))
        loc=g[i,:,:m].tolist()
        for j,k in enumerate(keys):
            z=body[k][u];st=r['obs'][u]['meta'][idx[j]]
            assert valid[i,j]==(st[0]=='ok')
            if valid[i,j]:
                rows.append(rules(q,z['sql'],j,st,loc,z,[False]*m))
                coords.append((i,j))
    x=np.stack(f);a=np.stack(rows)
    z=np.zeros((len(ids),m,a.shape[1]))
    z[tuple(map(list,zip(*coords)))]=a*.25
    return NS(x=x,z=np.concatenate([x,z],2),t=t,valid=valid,eq=eq,n=n,g=g,tag=tuple(keys),v=tag,idx=idx)
def cell(tag,r,w,body):
    b=panel(tag,r,w,body)
    a,bounds=additions(b);t=b.t
    fits={**a,**{k:fit(b,k)for k in METHODS}}
    coverage=dict(known=(t.lo==t.hi).sum(0).tolist(),known_valid=((t.lo==t.hi)&t.valid).sum(0).tolist(),
            wins=t.lo.sum(0).tolist(),complete=int((t.lo==t.hi).all(1).sum()))
    choices={k:deploy(b,k,v).tolist()for k,v in fits.items()}
    print('learned',tag,coverage,flush=True)
    return dict(fits=fits,coverage=coverage,bounds=bounds,choices=choices)
def run(s):
    d=dst(s);d.mkdir(exist_ok=True);p,f,t=names(s)
    assert not any(k.exists()for k in (p,f,t))
    body=records(s)
    r,fp=rerun(s,body)
    print('ready',s,write(p,r),write(f,dict(files=r['files'],fp=fp)),flush=True)
    w=public()
    result={k:cell(k,r,w,body)for k in PANELS}
    print('frozen',s,write(t,dict(panels=result,seen=sha(p),files=hashes(s))))
if __name__=='__main__':run(sys.argv[1])
