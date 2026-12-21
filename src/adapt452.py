"""Enroll ALFWorld pairs, one solver choice per request. No access to private outcomes."""
from trial437 import ROOT,HERE,build,policies,freeze,ghash,sha,read,write,NS,sys,os,np
from rank433 import maximum,cutoff,tail
from pending431 import threshold
from fractions import Fraction
from functools import lru_cache
import math
BASE=HERE/'adaptive452'
ROLL=BASE/'order.json'
REPS=48
BLOCK=32
HALF=Fraction(1,40)
FIVE=Fraction(1,20)
FAM=FIVE/REPS
def files():
    return dict(base=freeze(),plan=sha(ROOT/'notes'/'452_feedback_pre.md'),
        policy={k:sha(ROOT/'src'/(k+'.py'))for k in ('adapt452','pending431','rank433','reject422')})
def features():
    I=build(policies('7'))
    raw=I.F[:,1,:]-I.F[:,2,:]
    rms=np.maximum(.1,np.sqrt((raw[:I.nt]**2).mean(0)))
    diff=np.clip(raw/rms,-5,5)
    X=np.column_stack((np.ones(len(raw)),np.eye(6)[I.kind],diff))
    a=np.array([ghash('452|ties|'+i)for i in I.ids]).argsort().argsort()
    assert len(set(a))==len(raw)and I.nt==2284 and len(raw)==2951
    return NS(ids=I.ids,n=I.nt,x=X[:I.nt],dev=X[I.nt:],tie=a[:I.nt],td=a[I.nt:],
            pen=np.array([16.]+[64.]*6+[384.]*diff.shape[1]))
def part(y):
    a=y==1;b=y==0
    assert np.all(a|b|(y==-1))
    return a.astype(int)-b.astype(int)
def update(F,ix,y,k):
    X=F.x[ix]
    assert len(X)==len(y)and np.isin(y,[-1,1]).all()
    return k*(X.T@X),k*(X.T@y)
def start(F,wins,mode):
    h=np.diag(F.pen);g=np.zeros(len(h))
    if mode!='fail':
        ix=np.where(wins>=0)[0]
        u,v=update(F,ix,part(wins[ix]),1)
        h+=u;g+=v
    return h,g
def add(F,h,g,ix,z):
    take=z<2;X=ix[take]
    if len(X):
        u,v=update(F,X,-part(z[take]),3)
        h+=u;g+=v
def order(x,t):
    return np.lexsort((t,-x.round(10)))
def record(F,wins,newreader,mode,r):
    # newreader returns a fresh copy of the same row-addressable sealed ledger.
    h,g=start(F,wins,mode);unseen=np.where(wins<0)[0]
    stream=newreader();idx=[];values=[];sign=[];chunks=[]
    if mode=='shuffle':
        a=np.argsort([ghash('452|shuffle|'+str(r)+'|'+F.ids[i])for i in unseen])
        unseen=unseen[a]
    while len(unseen):
        coef=np.linalg.solve(h,g)
        score=F.x@coef
        if mode!='shuffle':unseen=unseen[order(score[unseen],F.tie[unseen])]
        q=unseen[:BLOCK]
        # The current list of IDs and each proposed sign are recorded before the marks.
        signed=(score[q].round(10)>0).astype(int).tolist()
        idx+=q.tolist();sign+=signed
        chunks.append(ghash(repr((q.tolist(),signed))))
        m=stream(q.copy(),signed.copy(),chunks[-1])
        assert np.isin(m,[0,1,2]).all()
        values+=m.tolist()
        if mode!='fixed':add(F,h,g,q,m)
        unseen=unseen[BLOCK:]
    assert sorted(idx)==np.where(wins<0)[0].tolist()and len(idx)==len(set(idx))
    if mode=='fixed':
        assert np.array_equal(np.array(idx),np.array(idx)[order(score[idx],F.tie[idx])])
    end=(F.dev@np.linalg.solve(h,g)).round(10)
    dev=order(end,F.td)
    last=(F.x@np.linalg.solve(h,g)).round(10)
    return dict(ids=idx,sign=sign,v=values,chunks=chunks,dt=dev.tolist(),
         plus=int((end>0).sum()),refit=(last[idx]>0).astype(int).tolist())
@lru_cache(None)
def limits(d):
    h=maximum(d,0)
    return dict(flat=cutoff(h),family=cutoff(h,FAM),net=cutoff(h,HALF))
def emissions(log,mode,dense=False):
    # Votes on attempted failures only. No reward from any pending task.
    I=np.array(log['ids'],int);n=len(I);dev=log['dt'];v=np.array(log['v'])
    z=(v==0).astype(int)-(v==1).astype(int)
    c=np.r_[0,z.cumsum()];k=int(c.argmax())
    L=limits(n)
    def prefix(k):return np.arange(n)<k
    def rule(mask,nn,**kw):
        use=I[mask].tolist()
        return dict(use=use,dev=dev[:nn],score=int(z[mask].sum()),**kw)
    out={}
    def amount(j):return int(math.floor((len(dev)*j)/max(n,1)+.5))
    out['positive']=rule(np.array(log['sign'],bool),log['plus'])
    if mode=='shuffle':
        out['refit']=rule(np.array(log['refit'],bool),log['plus'])
        return out
    for t,actual in [('best',k),('flat',k if c[k]>=L['flat']else 0),('family',k if c[k]>=L['family']else 0)]:
        out[t]=rule(prefix(actual),amount(actual),proposal=k,raw=int(c[k]),
             lower=int(c[k])-L['flat']+1 if k else 0,
             paid_lower=int(c[actual])-L['net']+1 if actual else 0,
             flat=int(c[k]>=L['flat']),family=int(c[k]>=L['family']))
    if dense:
        out['dense']=rule(prefix(0),0)
        out['joint']=rule(prefix(n),len(dev))
        out['refit']=rule(np.array(log['refit'],bool),log['plus'])
    return out
def one(F,r,wins,newreader):
    assert wins.shape==(F.n,)and np.isin(wins,[-1,0,1]).all()
    q={}
    for mode in ('fixed','adaptive','fail','shuffle'):
        rec=record(F,wins,newreader,mode,r)
        q[mode]=dict(trace=rec,policies=emissions(rec,mode,mode=='adaptive'))
    a=q['adaptive']['policies']['refit']
    b=q['shuffle']['policies']['refit']
    assert sorted(a['use'])==sorted(b['use'])and a['dev']==b['dev']
    assert q['fixed']['trace']['chunks'][0]==q['adaptive']['trace']['chunks'][0]
    return q
if __name__=='__main__':raise SystemExit('Run the evaluator-driven interface instead')
