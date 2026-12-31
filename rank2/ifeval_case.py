"""What changes the best-of-two vs best-of-32 IFEval finding? Development only."""
import os,json,sys,zipfile
from pathlib import Path
import numpy as np
from rank2.census_field import ppe_data
from rank2.trajectory import describe,exact
from rank2.source_transfer import sha,ROOT
from rank2.utility import auc
from rank2.decision import save
from v4 import leader_transfer
import ppe,crossfit

def comparison(y,s,models,w=None):
    n,t,j=s.shape
    if w is None:w=np.full(n,1/n)
    profiles,_,_,_,_,coef=exact(y,s)
    u=np.einsum('n,njk->jk',w,profiles@coef)
    a=w@auc(y,s)
    assert abs(w.sum()-1)<1e-12 and np.isfinite(a).all()
    leaders=[np.flatnonzero(r>=r.max()-1e-12).tolist() for r in u.T]
    ids=leaders[1]
    q=np.flatnonzero(a>=a.max()-1.e-12)
    return dict(n=n,models=models,leaders=leaders,q=q.tolist(),auc=a.tolist(),accuracy=u.tolist(),
        loss=float(u[:,-1].max()-u[ids,-1].mean()),auc_loss=float(u[:,-1].max()-u[q,-1].mean()))

def main():
    name='ifeval'
    y,s,m,groups,files,txt,meta=ppe_data(name)
    old=json.loads((ROOT/'rank2/evidence/census/ppe_ifeval_census.json').read_text())
    allslots,info=ppe.load(crossfit.DATA,name)
    errors=next(k for k in meta['models'] if meta['files'][k]['errors'])
    with zipfile.ZipFile(crossfit.DATA/'data.zip') as store:
        z=json.loads(store.read(f'data/ifeval_best_of_k/{errors}.json'))
        flags=ppe.standardize(z,sorted(map(ppe.tag,z)))[4]
    good=~flags.any(1)
    assert s.shape==(510,32,13) and errors==m[12] and (allslots['scores'][good,:,:13]==s).all()
    full=allslots['scores'][:,:,:13].copy()
    gy=allslots['y'].astype(np.uint8)
    assert np.array_equal(y,gy[good])
    check=comparison(y,s,m)
    np.testing.assert_allclose(old['utility'],check['accuracy'],atol=1e-13)
    cases=dict(valid=check,release_fill=comparison(gy,full,m),omit_model=comparison(gy,full[:,:,:12],m[:12]))
    for tag,score in [('top',full.max()+1.),('bottom',full.min()-1.)]:
        tmp=full.copy()
        tmp[:,:,12][flags]=score
        cases[tag]=comparison(gy,tmp,m)
    for tag,idx in [('first',np.arange(32)),('last',np.arange(32)[::-1])]:
        order=idx[np.argsort(-s[:,idx],axis=1,kind='stable')]
        strict=np.empty_like(order)
        np.put_along_axis(strict,order,np.arange(32,0,-1)[None,:,None],axis=1)
        cases[tag]=comparison(y,strict,m)
    ids=np.arange(len(y))
    unique=np.array([len(set(row))==32 for _,row in txt])
    cases['unique_only']=comparison(y[unique],s[unique],m)
    one=1/np.bincount(groups)[groups]
    cases['equal_prompt']=comparison(y,s,m,one/one.sum())
    supp=leader_transfer.scores()
    others=supp[name][good]
    cases['expanded']=comparison(y,np.concatenate([s,others],axis=2),m+list(supp['names']))
    # Leave out a response source at a time, still clustering queries across sources.
    keys=sorted(map(ppe.tag,z))
    gen=np.array([a for _,a in keys])[good]
    for i,h in enumerate(np.unique(gen)):
        take=gen!=h
        if take.any():cases['omit_'+str(h)]=comparison(y[take],s[take],m)
    # Difference in F32 between a winner selected on another prompt fold by
    # F2 or F32. Conditional on this finite data and resampled fold assignments.
    p,_,_,_,_,coef=exact(y,s)
    u=p@coef
    v=auc(y,s)
    stats=np.stack([u[:,:,1],v,u[:,:,3],u[:,:,7],u[:,:,15],u[:,:,-1]],axis=1)
    np.testing.assert_allclose(u.mean(0),np.array(old['utility']),atol=1e-13)
    rng=np.random.default_rng(19381112)
    Ng=int(groups.max())+1
    out=[];freq=[]
    for batch in range(16):
        train=(np.argsort(rng.random((256,Ng)),axis=1)<Ng//2)[:,groups]
        for test in [~train,train]:
            val=(~test)@stats.reshape(len(s),-1)
            val=val.reshape(256,stats.shape[1],-1)
            sel=val>=val.max(2,keepdims=True)-1.e-10
            f=sel/sel.sum(2,keepdims=True)
            perf=test@u[:,:,-1]
            out.append((f*perf[:,None]).sum(2)*2/len(y))
            freq.append(f)
    a=(np.stack(out)[::2]+np.stack(out)[1::2]).reshape(-1,stats.shape[1])/2
    cross=dict(seed=19381112,reps=len(a),methods=['F2','AUC','F4','F8','F16','F32'],accuracy=a.mean(0).tolist(),
               selected=np.mean(np.stack(freq),axis=(0,1)).tolist(),
               cost=(a[:,-1,None]-a).mean(0).tolist(),
               cost_sd=(a[:,-1,None]-a).std(0).tolist())
    for key,c in cases.items():print(key,c['n'],c['leaders'][1],c['leaders'][-1],round(100*c['loss'],3))
    print('crossfit',cross['cost'])
    return dict(code=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],cases=cases,crossfit=cross)

if __name__=='__main__':
    save(Path(os.environ['RANK_PRIVATE'])/'ifeval_robust.json',main())
