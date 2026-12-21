"""321. Issue an editable rule score and a keyed archive, then use them conditional on observable states."""
from inspect_audit import scan,ROOT,OUT,sha,read,write,path,sources
from inspect_cards import cases,parts,stripped,code,Tour,publish,tag
from bridge_fit import Issuer,gain,similarity,expit
import numpy as np, argparse,sys,itertools,os,time,json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
ARMS=['transfer','latest','arrival','neural','external','held','stack','local','omitted','nomemory','heldstack']
LIMITS=['four','two','stop']
SHORT=['transfer','latest','arrival','neural','external','stack']
def variants():
    return [(a,k)for a in ARMS for k in (LIMITS if a in SHORT else ['four'])]
def note():return ROOT/'notes'/'321_control_pre.md'
def source():return sources()+[ROOT/'src'/p for p in ('inspect_audit.py','inspect_issue.py','bridge_fit.py')]+[note(),ROOT/'notes/320_change.md']
def stem(job):return 'issue321_'+str(job)
def policy(job,arm,limit):return stem(job)+'_'+arm+'_'+limit
def constant(i):return 'static321_'+str(i)
def fixed(w):
    assert w.split=='dev'
    for j in range(4):
        name=constant(j)
        attempts={u:w.trace(u,[0,1,2,3],j)for u in w.uids}
        print('sealed',name,publish(w,name,source(),attempts,dict(rank=j)),flush=True)
def descriptors(w,ids):
    q=[];features=[[],[]]
    for u in ids:
        title=[];detail=[]
        q.append(' '.join(parts(stripped(w.b.tasks[u]['instruction']))))
        shortlist=w.menu(u)[:4]
        assert len(shortlist)==4
        for j,z in enumerate(shortlist):
            assert z.pos==j
            x=(1.,*z.feats,z.score,.25*j,1./(1.+j),float(j==0),float(j<=1))
            title.append(x)
            c=w.read(u,j)
            detail.append((*x,*c.f,c.coverage,c.option,c.detail,c.value))
        features[0].append(title);features[1].append(detail)
    z=[np.asarray(a,float)for a in features]
    assert all(np.isfinite(a).all()for a in z)
    return q,z
def base(v):
    ids=v.db.live
    q,X=descriptors(v.db.w,[v.db.ids[i]for i in ids])
    z,T=descriptors(v.dev.w,v.dev.ids)
    K,H=similarity(q,z)
    training=np.flatnonzero(ids%5!=4)
    probes=np.flatnonzero(ids%5==4)
    assert np.array_equal(ids[training],v.db.training)and np.array_equal(ids[probes],v.db.judge)
    assert not set(ids[probes])&set(np.flatnonzero(v.seen))
    wgt=gain(ids[training]//750,ids[probes]//750)
    return X,T,K,H,training,probes,wgt
@dataclass
class Output:
    values:dict
    parts:dict
    arrays:dict
    errors:dict
def augment(x,y):return np.concatenate((x,4.*y[:,:,None]),axis=2)
def solve(q,F,Q,K,H,L,U,wgt,target,arrival,now,test,params=None):
    params=params or dict(R=8.,M=.1,alpha=1.)
    assert len(U)==len(wgt)
    assert np.max(wgt)<=4.1 and np.min(wgt)>=3.9
    d=Issuer(F,K,L,U,**params)
    answer={};pieces={};arrays={};errors={}
    answer['neural']=test
    def run(key,engine,b,forecast=test,features=Q,g=None):
        v=engine.fit(b,g)
        u,m=v.parts(features,H)
        assert u.shape==forecast.shape and np.isfinite(u).all() and np.isfinite(m).all()
        answer[key]=u+m+forecast
        pieces[key]=np.stack([u,m])
        arrays[key+'_program']=v.coef
        arrays[key+'_episodes']=v.charges
        errors[key]=v.error
        if key=='transfer':answer['omitted']=u+forecast
    # Each training target below is limited to L. Only the two explicitly held-out controls use target[U].
    delta=-(now[U]-arrival[U])*wgt[:,None]
    r=target[L]-arrival[L]
    run('transfer',d,r,g=delta)
    run('latest',d,target[L]-now[L])
    run('arrival',d,r)
    run('external',d,target[L],forecast=np.zeros_like(test))
    for k,a,b in [('local','alpha',0.),('nomemory','M',0.)]:
        run(k,Issuer(F,K,L,U,**{**params,a:b}),r,g=delta)
    run('held',Issuer(F,K,U,[],**params),target[U]-now[U])
    for key,I in [('stack',L),('heldstack',U)]:
        run(key,Issuer(augment(F,now),K,I,[],**params),target[I],features=augment(Q,test),forecast=np.zeros_like(test))
    assert set(answer)==set(ARMS)
    return Output(answer,pieces,arrays,errors)
def models(v):
    X,T,K,H,L,U,wgt=base(v);ids=v.db.live
    target=(v.db.values[ids]==1.).astype(float)
    result=[]
    for j in range(2):
        view=solve(j,X[j],T[j],K,H,L,U,wgt,target,expit(v.arr[ids,j]),expit(v.now[ids,j]),expit(v.test[:,j]))
        result.append(view)
        print('stationarity',v.job,j,max(view.errors.values()),flush=True)
    return {k:np.stack([v.values[k]for v in result],axis=1)for k in ARMS},result
def decide(w,scores,limit,return_mask=False):
    """Handle one candidate at a time. Full latent tables never enter the callback. Its inputs include no outcome."""
    ids={u:i for i,u in enumerate(w.uids)}
    assert scores.shape==(len(ids),2,4)
    mask=np.zeros_like(scores,bool)
    def see(u,j,view):
        idx=ids[u],view,j
        v=float(scores[idx])
        assert np.isfinite(v)
        mask[idx]=1
        return v
    def next_step(menu,observed):
        u=menu[0].u;now=[c.listing.pos for c in observed]
        eligible=[c.pos for c in menu[:4]if c.pos not in now]
        assert len(eligible)+len(now)==4
        if limit=='four'and eligible:return 'open',eligible[0]
        if limit=='two'and len(now)==1:return 'open',max(eligible,key=lambda j:see(u,j,0))
        known=[(j,see(u,j,1))for j in now]
        j,s=max(known,key=lambda z:z[1])
        if limit=='stop'and s<.7 and eligible:
            return 'open',max(eligible,key=lambda h:see(u,h,0))if len(eligible)>1 else eligible[0]
        assert limit in LIMITS
        return 'commit',j
    actions=w.play(w.uids,lambda batch:[next_step(*b)for b in batch])
    if return_mask:return actions,mask
    return actions
def cost(mask,k):
    total=int(mask.sum())
    return dict(decisions=total,browser=int(mask[:,0].sum()),detail=int(mask[:,1].sum()),model=0 if k=='external'else total)
def emit(v,tables):
    w=v.dev.w;out={};masks={};art=sha(v.d/'reader_check.json')
    for k,l in variants():
        name=policy(v.job,k,l);t=tables[k]
        z,r=decide(w,t,l,return_mask=True)
        # A replay with every unrequested score made unreadable must make exactly the same choices.
        assert z==decide(w,np.where(r,t,np.nan),l)
        costs=cost(r,k)
        info=dict(job=v.job,arm=k,limit=l,weights=art,**costs)
        out[name]=publish(w,name,source(),z,info)
        masks[k+'_'+l]=r
        print('sealed',name,costs,flush=True)
    return out,masks
def check(v):
    verified=read(v.d/'reader_check.json')
    assert verified['job']==v.job and verified['done']==sha(v.d/'done.json')and verified['code']==sha(ROOT/'src'/'inspect_audit.py')
    assert verified['checked']==sha(path(v.a.pool,'checked'))
def run(job):
    tic=time.monotonic()
    v=scan(job);check(v)
    tables,answers=models(v)
    print('computed',job,round(time.monotonic()-tic,1),flush=True)
    logs,observed=emit(v,tables)
    arrays={'pred_'+k:v for k,v in tables.items()}
    for j,obj in enumerate(answers):
        arrays.update({str(j)+'_'+key:t for key,t in obj.arrays.items()})
        arrays.update({str(j)+'_'+key+'_votes':t for key,t in obj.parts.items()})
    arrays.update({'mask_'+k:v for k,v in observed.items()})
    arrays['addresses']=v.db.live
    p=OUT/(stem(job)+'_policy.npz');assert not p.exists()
    np.savez_compressed(p,**arrays)
    assert len(logs)==len(variants())
    digest=write(cases(stem(job),'policy'),dict(reader=sha(v.d/'reader_check.json'),input=job,issued=logs,
               code={p.name:sha(p)for p in source()},npz=sha(p),time=time.monotonic()-tic,job=os.environ['SLURM_JOB_ID']))
    print('published',job,digest,len(logs),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='baseline':fixed(Tour('dev'))
    else:
        for job in sys.argv[1:]:run(job)
