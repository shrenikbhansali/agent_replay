"""Per-request oracle bounds for a class of additive calibrators."""
import itertools
import argparse
import csv
import importlib
import numpy as np
from cl_alias_report import read,HIST,H,SEEDS,expected,TABLE,score
from cl_delta_report import DEST,save,grouped
from cl_reopen import PRIMARY

def optimum(z,y):
    z=np.asarray(z,dtype='float64')
    n,w,c=z.shape
    assert c==3 and y.shape==(n,w)
    assert np.isfinite(z).all() and (y>=0).all() and (y<c).all()
    gold=np.take_along_axis(z,y[:,:,None],2)
    edges=np.stack([np.where((y==a)[:,:,None],gold-z,np.inf).min(1) for a in range(c)],axis=1)
    assert np.isfinite(edges).all()
    a,b,d=0,1,2
    cycles=np.stack([(edges[:,i,j]+edges[:,j,i])/2 for i,j in ((0,1),(1,2),(2,0))]
                    +[(edges[:,i,j]+edges[:,j,k]+edges[:,k,i])/3 for i,j,k in ((a,b,d),(a,d,b))],1)
    optimum=cycles.min(1)
    # A zero edge from a virtual source to each vertex. At most c-1 real arcs.
    dist=np.zeros((n,c))
    cost=edges-optimum[:,None,None]
    for k in range(c):cost[:,k,k]=0.
    for _ in range(c-1):dist=np.minimum(dist,(dist[:,:,None]+cost).min(1))
    scores=z+dist[:,None,:]
    found=(np.take_along_axis(scores,y[:,:,None],axis=-1)
            -np.where(y[:,:,None]==np.arange(c),-np.inf,scores)).min((1,2))
    assert np.allclose(found,optimum,atol=1.e-10,rtol=1.e-10)
    return optimum,dist,cycles

def verify():
    from scipy.optimize import linprog
    rng=np.random.default_rng(191)
    x=rng.normal(size=(100,81,3))
    y=TABLE.T[rng.integers(4,size=len(x))]
    x[0]=0.
    x[1]=np.eye(3)[y[1]]+np.array([200.,-3.,8.])
    # All pairwise cycles positive. Only a length-three cycle blocks the rule.
    x[2]=-np.array([[0,-1,3],[3,0,-1],[-1,3,0.]])[y[2]]
    m,b,r=optimum(x,y)
    assert m[0]==0 and m[1]==1 and m[2]==-1 and min(r[2,:3])>0
    offset=rng.normal(size=(len(x),1,3))*120
    assert np.allclose(m,optimum(x+offset,y)[0])
    for z,t,f in zip(x,y,m):
        A=[];B=[]
        for j,a in enumerate(t):
            for v in set(range(3))-{a}:
                A.append([int(k==v)-int(k==a)for k in range(3)]+[1.])
                B.append(z[j,a]-z[j,v])
        out=linprog([0.,0.,0.,-1.],A,B,bounds=[(None,None)]*4,method='highs')
        assert out.success and np.isclose(-out.fun,f,atol=1e-8)
    print('passed 100 independent oracle LP tests',flush=True)

def metrics(z,col):
    z=z.astype(float)
    goal=TABLE.T[col]
    margin,b,cy=optimum(z,goal)
    feasible=margin>0.
    direct=(z.argmax(2)==goal).all(1)
    fixed=z-z.mean(1,keepdims=True)
    centered=(fixed.argmax(2)==goal).all(1)
    unit=score(z)['inv3'].argmax(1)==col
    assert not np.any((direct|centered)&~feasible)
    assert np.array_equal(feasible,((z+b[:,None,:]).argmax(2)==goal).all(1)&(margin>0))
    return dict(direct=direct,centered=centered,oracle=feasible,zero=margin==0,margin=margin,
        infimum_linf=np.maximum(0.,-margin/2),inv3=unit,only_inv3=unit&~feasible,
        only_oracle=feasible&~unit,cycle3only=(cy[:,:3].min(1)>0)&~feasible)

def decomposition(prior,z,y):
    d=z.astype(float)-prior.astype(float)
    d=d-d.mean(-1,keepdims=True)
    common=d.mean(1,keepdims=True)
    shift=common.mean(0,keepdims=True)
    local=common.copy()
    for k in np.unique(y):local[y==k]=common[y==k].mean(0)
    ss=lambda x:(x*x).sum()
    total=ss(d)
    assert total>0
    assert np.isclose(ss(d-common)+ss(common)*81,total)
    x={k:1-ss(d-t)/total for k,t in zip(('global_offset','ordinary_offset','request_offset'),(shift,local,common))}
    assert -1e-9<=x['global_offset']<=x['ordinary_offset']+1e-9<=x['request_offset']+2e-9<=1+3e-9
    return dict(total=total,**x)

def apply(m,studies):
    obs=[];details=[];energy=[];measures=None
    arms={}
    for study in studies:
        source=DEST/('reopen_'+m+(''if study=='reopen'else '_'+study))
        with open(source/'pooled.csv')as f:arms[study]=list(dict.fromkeys(q['arm']for q in csv.DictReader(f)))
    for s in SEEDS:
        pool=[]
        for h in HIST:
            warm=read(m,s,h,'warm')[0]['B_active']
            parent=read(m,s,h,'other')[0]
            z=parent['B_active']
            col,y=expected(s,h,'B','other')
            pool.append(((warm.argmax(2)==TABLE.T[col]).all(1)&(z.argmax(2)==y[:,None]).all(1),warm,parent,col))
        strict=np.stack([p[0]for p in pool]).all(0)
        assert strict.any()
        for h,(_,warm,parent,col)in enumerate(pool):
            z=parent['B_active']
            start=metrics(z,col)
            energy.append(dict(model=m,seed=s,h=h,**decomposition(warm,z,parent['B_fallback'][:,0].argmax(-1))))
            def store(study,k,x):
                nonlocal measures
                t=metrics(x,col)
                t['new_feasible']=t['oracle']&~start['oracle']
                t['restored_impossible']=t['direct']&~start['oracle']
                t['restored_possible']=t['direct']&start['oracle']
                t['now_predicted']=t['inv3']&~start['inv3']
                t['lost_prediction']=~t['inv3']&start['inv3']
                measures=list(t)
                head=dict(model=m,seed=s,h=h,study=study,arm=k)
                for j in range(H):
                    details.append(dict(**head,idx=j,strict=int(strict[j]),**{key:float(b[j])for key,b in t.items()}))
                for name,mask in [('all',np.ones(H,bool)),('strict',strict)]:
                    obs.append(dict(**head,subset=name,n=int(mask.sum()),**{key:v[mask].mean()for key,v in t.items()}))
            store('original','warm',warm)
            store('original','other',z)
            for study in studies:
                report=importlib.import_module('cl_'+study+'_report')
                for arm in arms[study]:
                    logs=report.read(m,s,h,arm,parent)[0]
                    store(study,arm,logs[PRIMARY]['B_active'])
        print('checked',m,s,strict.sum(),len(obs),flush=True)
    out=DEST/('offset_oracle_'+m+'_'+'_'.join(studies))
    save(out/'energy.csv',energy)
    save(out/'requests.csv',details)
    save(out/'agents.csv',obs)
    save(out/'energy_mean.csv',list(grouped(energy,['model'],list(energy[0])[4:],True)))
    keys=('study','arm','subset')
    def group(cols):
        lookup=lambda r:tuple(r[k]for k in cols)
        for key,vals in itertools.groupby(sorted(obs,key=lookup),lookup):
            v=list(vals);n=sum(r['n']for r in v)
            totals={k:sum(r['n']*r[k]for r in v)/n for k in measures}
            yield dict(model=m,**dict(zip(cols,key)),n=n,**totals)
    save(out/'split.csv',list(group(('seed',*keys))))
    pooled=list(group(keys))
    save(out/'pooled.csv',pooled)
    for r in pooled:
        if r['subset']=='all':print(m,r['study'],r['arm'],*[round(r[k]*100,2)for k in ('direct','centered','oracle','inv3','only_inv3','restored_impossible')],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['both','olmo1','olmo7','check'])
    p.add_argument('study',nargs='*')
    args=p.parse_args()
    verify()
    if args.model!='check':
        for m in (['olmo1','olmo7']if args.model=='both'else [args.model]):apply(m,args.study)
