"""Public state for one early trial and subsequent deployment of ALFWorld solvers."""
from program436 import (ROOT,HERE,SEED,Task,li,L,T,read,write,sha,ghash,np,rank,shuffled,
                       source,place,policies,query,table,evaluate,destination,NS)
from native435 import CAP,requests
from skill_search import ti
import math,sys,os
LABEL=('old','joint','dense')
POST=3
REFS=(0,2)
REPS=tuple(range(12))
N=10
BASE=HERE/'routing437'
SCORES=BASE/'orders.json'
SELECTED=BASE/'decisions.json'
GRADE=BASE/'assessment.json'
def positive(r):return BASE/f'approved{r}.json'
def groups():
    q=requests()
    return q['trial']+q['dev']
def batch(i):
    assert 0<=i<N
    return groups()[i::N]
def freeze():
    z=[ROOT/'src'/(k+'.py')for k in ['program436','trial437','rank433']]
    return {p.name:sha(p)for p in [*z,ROOT/'notes'/'437_native_routing_pre.md',place('7'),source('7')/'complete.json']}
def instructions(t):
    words=t.initial.split('Your task is to: ')[1].lower().strip().strip('.').split()
    kind=next((k for k in ('heat','hot','cool','clean')if k in words),None)
    if kind=='hot':kind='heat'
    if kind is None:kind='two'if 'two'in words else 'light'if words[0]in ('examine','look')else 'put'
    return kind,words[-1]
def sort(t,y):
    return sorted(shuffled(t,SEED),key=lambda i:-y[t.types[i]])
def information(p,u):
    t=Task.parse(p.q['text'][u]);g=t.ix
    k,goal=instructions(t)
    a=query(p.mem,t)
    f=table(p.m,p.mem,a,g)
    z=evaluate(p.model,f)
    Z=np.stack([p.original[g],z,p.dense[g]])
    rankings=np.array([sort(t,x)for x in Z],int)
    assert rankings[1].tolist()==p.order[u] and rankings[0].tolist()==rank(t,p.original,SEED)
    identical=np.all(rankings[:,None,:]==rankings[None,:,:],axis=2)
    if k=='light':
        sec=np.array([sort(t,x[ti[goal]])for x in (p.original,p.new,p.dense)],int)
        identical&=np.all(sec[:,None,:]==sec[None,:,:],axis=2)
    # Estimate how many paid inspections fit after the obligatory interactions.
    allowance=dict(put=7,light=8,heat=5,cool=5,clean=5,two=4)[k]
    measures=np.stack([*f.values(),z])
    features=[]
    for i,rr in enumerate(rankings):
        h=np.asarray(t.types)[rr]
        remain=np.minimum(allowance,np.cumsum(a.local_cost[h]))-np.r_[0,np.minimum(allowance,np.cumsum(a.local_cost[h]))[:-1]]
        weight=remain/a.local_cost[h]
        other=np.delete(rankings,i,axis=0)
        first=measures[:,h[0]]
        early=measures[:,h[:3]].mean(1)
        budget=measures[:,h]@weight/max(1,weight.sum())
        agree=np.equal(other,rr[None]).mean(0)
        features.append(np.r_[first,early,budget,weight.sum(),agree[0],agree[:3].mean(),
                 np.dot(f['hit'][h],weight),np.dot(f['matched'][h],weight),len(set(h[:4]))])
    A=np.stack(features);assert np.isfinite(A).all()
    return k,A-A.mean(0),identical
def build(p):
    ids=p.q['trial']+p.q['dev']
    records=[information(p,u)for u in ids]
    groups=sorted(set(k for k,_,_ in records))
    F=np.stack([f for k,f,_ in records])
    identical=np.stack([a for k,f,a in records])
    kind=np.array([groups.index(k)for k,f,_ in records],int)
    assert groups==['clean','cool','heat','light','put','two'],groups
    return NS(ids=ids,nt=len(p.q['trial']),ix={u:i for i,u in enumerate(ids)},groups=groups,kind=kind,F=F,same=identical)
def fit(info,wins):
    import agent_signals
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    I=np.array([info.ix[u]for u in wins],int)
    Y=np.array([LABEL.index(v['agent'])for v in wins.values()])
    assert len(I)>0 and max(I)<info.nt and set(Y)=={0,1,2}
    F=info.F
    rms=np.maximum(.1,np.sqrt((F[I]**2).mean((0,1))))
    f=np.clip(F/rms,-5,5)
    one=np.eye(3)
    kind=np.eye(6)[info.kind]
    d=np.concatenate([np.tile(one[None],(len(F),1,1)),(kind[:,None,:,None]*one[None,:,None,:]).reshape(len(F),3,-1),f],axis=2)
    y=one[Y];x=d[I]
    penalty=np.repeat([4.,16.,96.],[3,18,f.shape[-1]])
    def fun(w):
        z=np.einsum('tij,j->ti',x,w)
        s=z-logsumexp(z,axis=1,keepdims=True)
        loss=-(y*s).sum()+.5*(penalty*w)@w
        grad=np.einsum('tij,ti->j',x,np.exp(s)-y)+penalty*w
        return loss,grad
    ans=minimize(fun,np.zeros(d.shape[-1]),jac=True,method='L-BFGS-B',
                 options=dict(ftol=2e-14,gtol=2e-7,maxiter=2000,maxls=80))
    assert np.max(abs(ans.jac))<.003,ans.message
    z=np.einsum('tij,j->ti',d,ans.x)
    assert z.shape==(len(info.ids),3) and np.isfinite(z).all()
    return z,dict(params=ans.x.tolist(),norm=rms.tolist(),iterations=int(ans.nit),objective=float(ans.fun),gradient=float(np.max(abs(ans.jac))))
def primary(z,info,wins,ref):
    alt=z.copy();alt[:,ref]=-np.inf
    a=alt.argmax(1)
    n=np.arange(len(a));score=(z[n,a]-z[:,ref]).round(10)
    alias=info.same[n,a,ref]
    keys=[(-float(s),ghash('437|tie|'+u))for u,s in zip(info.ids,score)]
    opt=[i for i,u in enumerate(info.ids)if u not in wins and not alias[i]]
    lists=[sorted((i for i in opt if (i<info.nt)==b),key=lambda i:keys[i])for b in (True,False)]
    return dict(ref=ref,alt=a.tolist(),score=score.tolist(),alias=alias.tolist(),trial=lists[0],dev=lists[1])
def plan(info,wins):
    z,w=fit(info,wins)
    return dict(model=w,choices=[primary(z,info,wins,ref)for ref in REFS])
def release(r):
    a=read(positive(r));assert a['freeze']==freeze() and a['r']==r
    wins=a['wins']
    for v in wins.values():
        assert v['status']['win'] and v['agent']in LABEL and v['log'][-1][2]
        assert not any(x[2]for x in v['log'][:-1]) and len(v['log'])==v['status']['commands']<=CAP
    return wins
def order():
    # Public fit. There is no input here for an unsuccessful agent or any deferred status.
    info=build(policies('7'))
    summary=[]
    for r in REPS:
        wins=release(r)
        assert set(wins).issubset(info.ids[:info.nt])
        rec=plan(info,wins)
        summary.append(dict(r=r,frozen=sha(positive(r)),**rec))
        print('locked',r,len(wins),[(c['ref'],len(c['trial']),len(c['dev']))for c in rec['choices']],flush=True)
    print('ranks',write(SCORES,dict(freeze=freeze(),ids=info.ids,ranking=summary)),flush=True)
if __name__=='__main__':
    os.umask(0o077);order()
