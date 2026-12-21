"""Trace reconstruction and observation-level checks for 319. Does not open any development rewards."""
from inspect_reader import ROOT,OUT,path,source,load,files,Inputs,label,sources,checkfile,schedule,sha,read,write
from pathlib import Path
import os,sys,time,numpy as np,hashlib
from types import SimpleNamespace
def locate(job):
    d,=[p for p in (ROOT/'runs').glob(f'view319_*_{job}')if(p/'done.json').exists()]
    return d
def scan(job,db=None,dev=None):
    d=locate(job)
    q=SimpleNamespace(**read(d/'args.json'))
    m=read(d/'done.json')
    assert d.name==label(q)+'_'+job and label(q)==m['name']and m['readout']<.2
    pinned=read(d/'hashes.json')
    for p in sources():assert pinned[p.name]==sha(p)==sha(d/'code'/p.name)
    assert len(m['adapters'])==4 and all(sha(d/f'adapter{j}'/'adapter_model.safetensors')==v for j,v in enumerate(m['adapters']))
    assert m['counts']['steps']==4*q.steps and m['counts']['train']>0
    if db is None:db=Inputs(q.pool)
    if dev is None:dev=Inputs(q.pool,'dev')
    assert db.pool==q.pool and (db.split,dev.split)==('train','dev')
    remote=read(path(q.pool,'checked'))
    assert remote['source']==sha(path(q.pool,'collected')) and remote['replay']==sha(ROOT/'src'/'inspect_replay.py')
    assert remote['actions']==read(path(q.pool,'collected'))['attempts']
    assert set(db.ids).isdisjoint(dev.ids)
    assert m['train']==db.signature()and m['dev']==dev.signature()
    acc={};keys=[];previous=None
    def values(key,n):
        v=checkfile(d/(key+'.npy'),m['files'][key])
        assert np.isfinite(v).all()and v.shape==(n,2,4)
        keys.append((key,v.size));return v
    arrival=np.full((len(db.ids),2,4),np.nan)
    seen=np.zeros(len(db.ids),int)
    for j in range(4):
        now,ok,judge=db.fold(j)
        assert not(set(now)&set(range(j*750)))
        arrival[now]=values('arrive'+str(j),len(now))
        if j:assert np.array_equal(values('again'+str(j),64),previous)
        previous=values('cal'+str(j),64)
        tk='ticket'+str(j)
        ticket=checkfile(d/(tk+'.npy'),m['files'][tk])
        assert np.array_equal(ticket,schedule(q,db,j))
        assert set(ticket.ravel())<=set(ok) and not set(ticket.ravel())&set(db.judge)
        trace='log'+str(j)
        vals=checkfile(d/(trace+'.npy'),m['files'][trace])
        assert vals.shape==(q.steps,2) and np.isfinite(vals).all()and np.all(vals[:,1]>0)
        np.add.at(seen,ticket.ravel(),1)
    assert seen.sum()==32*q.steps and not seen[db.judge].any()and not seen[db.empty].any()
    latest=np.full_like(arrival,np.nan)
    latest[db.live]=values('latest',len(db.live))
    assert np.array_equal(previous,latest[db.judge[:64]])
    result=values('dev',len(dev.live))
    assert len(dev.live)==len(dev.ids)==678 and not len(dev.empty)
    assert np.isfinite(arrival[db.live]).all()and not np.isfinite(arrival[db.empty]).any()
    assert keys==[(z['reason'],z['prompts'])for z in m['charges']]
    assert sum(z['eval']for z in m['charges'])==m['counts']['eval']
    return SimpleNamespace(d=d,a=q,m=m,db=db,dev=dev,arr=arrival,now=latest,test=result,seen=seen,job=job)
def describe(v):
    # Stage-wise diagnostics using training labels only. The "unused" group has no gradient exposures.
    from scipy.special import expit
    rows=[]
    db=v.db;timeidx=np.arange(len(db.ids))//750
    for t in [0,1,2,3,4]:
        for f,I in [('practice',db.training),('held',db.judge),('touched',np.flatnonzero(v.seen)),('untouched',db.training[v.seen[db.training]==0])]:
            I=I if t==4 else I[timeidx[I]==t]
            if not len(I):continue
            y=(db.values[I]==1.).astype(float)
            for k in [0,1]:
                for point,Q in [('arrival',v.arr),('latest',v.now)]:
                    z=Q[I,k];p=expit(z);b=y-p
                    best=np.argmax(z,axis=1)
                    rows.append(dict(t=t,sample=f,n=len(I),view=k,point=point,mean=p.mean(),target=y.mean(),residual=b.mean(),
                        top=np.take_along_axis(y,best[:,None],axis=1).mean(),brier=(b*b).mean(),ce=(np.logaddexp(0.,z)-y*z).mean()))
    return rows
def confirm(job):
    tic=time.monotonic();v=scan(job)
    from factor307 import write as table
    rows=describe(v)
    p=OUT/(v.m['name']+'_fit.csv')
    table(p,rows)
    obj=dict(done=sha(v.d/'done.json'),code=sha(Path(__file__)),job=job,checked=sha(path(v.a.pool,'checked')),info=sha(p),
             n=len(v.db.live),used=int((v.seen>0).sum()),withheld=len(v.db.judge),tickets=int(v.seen.sum()),grader=os.environ['SLURM_JOB_ID'])
    for r in rows:
        if r['t']==4 and r['sample']in ('held','touched'):
            print('profile',job,r['sample'],r['view'],r['point'],*[round(float(r[t]),4)for t in ('mean','target','top','brier')],flush=True)
    print('verified',job,write(v.d/'reader_check.json',obj),obj['used'],round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:confirm(job)
