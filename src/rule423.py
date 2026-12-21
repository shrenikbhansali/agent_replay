"""Compile revised policies from approved programs only. No private verifier or rejection data."""
from check423 import ROOT,OUT,checked,artifacts,pins,load,sha,read,write,pairs,fold,FOLDS,np
from pair423 import ORDER
from querybasis import qinfo,rules
from scipy.special import expit
from scipy.optimize import minimize
import sys,math,collections
PRIMARY='D_DM'
def record(s,k):return OUT/f'policies_{s}_{k}.json'
def sources(s):
    return pins(s)|{p.name:sha(p)for p in [ROOT/'src'/(x+'.py')for x in ('rule423','querybasis','graph_tasks')]}
def public(b,I):
    # Every execution used in these features is public. Ordered duplicates give votes.
    z=[];first=[];typed=[]
    for u in I:
        item=b.ms[u];a,c=item['pair'];q=qinfo(b.W[u]['q']);eq=item['eq']
        first.append(int(ORDER.index(c)<ORDER.index(a)))
        typed.append(int(c==1))
        def row(j):
            v=rules(q,item['docs'][j]['sql'],j,item['meta'][j],eq,item['docs'][j],[False]*6)
            return np.r_[np.eye(6)[j],v*.25]
        support=[eq[0].count(eq[0][j])for j in (a,c)]
        assert support[0]>=support[1]
        z.append(np.r_[1.,float(support[0]==support[1]),.4*(support[1]-support[0]),row(c)-row(a)])
    return np.asarray(z),np.asarray(first),np.asarray(typed)
def fit(x,y):
    assert len(x)==len(y)and len(y)>25
    def loss(w):
        z=x@w
        f=np.logaddexp(0,z)-y*z
        return f.sum()+.5*(w@w),x.T@(expit(z)-y)+w
    est=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1.e-13,'maxiter':500,'gtol':1.e-8})
    g=float(abs(est.jac).max())
    assert np.isfinite(est.fun)and g<.001,(g,est.message)
    return est.x,dict(w=est.x.tolist(),loss=float(est.fun),grad=g,steps=int(est.nit))
def flatten(data,I,U):
    """Main profiles on all pairs and out-of-fold profiles on positive pairs."""
    actual={};cross={}
    assert data['full']['ids']==I
    rows=[u for tag in FOLDS[:-1]for u in data[tag]['ids']]
    pos={u:i for i,u in enumerate(rows)}
    assert len(rows)==len(pos)and set(rows)==set(U)
    ref=[pos[u]for u in U]
    def feature(arr):
        assert arr.shape[1:]==(2,3)
        ll=arr[:,:,0];n=arr[:,:,1]
        return np.column_stack([(ll[:,1]/n[:,1]-ll[:,0]/n[:,0]),ll[:,1]-ll[:,0]])
    for v in 'BDM':
        for k in 'DMX':
            actual[v+k]=feature(np.array(data['full']['score'][v][k],float))
            cross[v+k]=feature(np.vstack([np.array(data[tag]['score'][v][k],float)for tag in FOLDS[:-1]])[ref])
    return actual,cross
def squash(raw):
    # Length-normalized and total log scores, with a bounded transform for extreme outliers.
    return np.column_stack([np.tanh(raw[:,0]/.2),np.tanh(raw[:,1]/8.),.30*np.sign(raw)])
def make(b,actual,cross):
    I=pairs(b);P=[u for u in I if u in b.A];pids=np.array([u in b.A for u in I])
    folds=np.array([fold(b,u)for u in P],int)
    y=np.array([int(b.A[u]==b.ms[u]['pair'][1])for u in P])
    z,first,typed=public(b,I);zp=z[pids]
    deploy={};cv={};coef={}
    def fixed(key,x,c=None):
        a=np.asarray(x,int);d=np.asarray(x[pids]if c is None else c,int)
        assert a.shape==(len(I),)and d.shape==(len(P),)and np.isin(a,[0,1]).all() and np.isin(d,[0,1]).all()
        assert key not in deploy
        deploy[key]=a.tolist();cv[key]=d.tolist()
    fixed('plurality',np.zeros(len(I),int))
    fixed('first',first);fixed('typed',typed);fixed('other',np.ones(len(I),int))
    for k in actual:
        for j,name in enumerate(('mean','sum')):
            fixed(name+'_'+k,actual[k][:,j]>0,cross[k][:,j]>0)
    def learn(key,keys,hand=True):
        x=np.column_stack(([z]if hand else [z[:,:1]])+[squash(actual[q])for q in keys])
        p=np.column_stack(([zp]if hand else [zp[:,:1]])+[squash(cross[q])for q in keys])
        w,h=fit(p,y);c=np.zeros(len(y),int)
        for i in (0,1):
            train=folds!=i
            loc,_=fit(p[train],y[train])
            c[~train]=p[~train]@loc>0
        fixed(key,x@w>0,c)
        coef[key]=dict(keys=keys,hand=hand,**h)
    learn('structure',[])
    for v in 'BDM':
        for k in ('D','M','X','DM','DX','MX','DMX'):
            learn(v+'_'+k,[v+t for t in k])
        learn('only_'+v,[v+'D',v+'M'],False)
    learn('both',[v+t for v in 'DM' for t in 'DM'])
    learn('all',[v+t for v in 'BDM' for t in 'DMX'])
    # This is a heuristic for designing a selector on positives, not an independent evaluation.
    candidates=['plurality','first','structure']+[v+'_'+k for v in 'BDM'for k in ('D','M','X','DM','DMX')]+['both','all']
    def best(tag,score):
        key=max(candidates,key=lambda a:score[a])
        fixed(tag,np.array(deploy[key]),np.array(cv[key]))
        return key
    choice={}
    choice['cv']=best('chooseCV',{a:sum(y==np.asarray(cv[a]))for a in candidates})
    choice['insample']=best('chooseTrain',{a:sum(y==np.asarray(deploy[a])[pids])for a in candidates})
    # Stress test. Memorize positive task IDs exactly and otherwise keep the plurality policy.
    mem=np.zeros(len(I),int);mem[pids]=y
    fixed('memorize',mem,np.zeros(len(y),int))
    assert PRIMARY in deploy
    return dict(ids=I,train=P,deploy=deploy,cv=cv,coef=coef,choice=choice,primary=PRIMARY)
def run(s,k):
    k=int(k);b=load(k);data=checked(s,k,b)
    I=pairs(b);P=[u for u in I if u in b.A]
    scores=flatten(data,I,P)
    doc=make(b,*scores)
    p=record(s,k);assert not p.exists()
    print('locked',s,k,len(I),len(P),len(doc['deploy']),doc['choice'],write(p,
        dict(files=sources(s),inputs=sha(artifacts(s,k)),release=b.release,public=b.pub,**doc)),flush=True)
def decisions(s,k,b):
    r=read(record(s,k))
    assert r['files']==sources(s)and r['release']==b.release and r['inputs']==sha(artifacts(s,k))
    assert r['ids']==pairs(b)and r['public']==b.pub and r['primary']==PRIMARY
    return r
if __name__=='__main__':run(*sys.argv[1:])

