"""Product-law attribution for prompt resampling and opponent randomization."""
from pathlib import Path
import os,sys
import numpy as np
import ppe,match,curves,crossfit as c
from v4 import leader_transfer
from rank2.decision import save

def evaluate(i,j,d,u):
    return np.stack([i!=j,d[i,j],np.square(u[i]-u[j])],axis=-1)

def stats(a,b,f,g,d,u):
    # Grid indexed as [a b] [f g], rows are prompt draws and columns are files.
    whole=.5*(evaluate(a,g,d,u)+evaluate(b,f,d,u))
    opp=.5*(evaluate(a,b,d,u)+evaluate(f,g,d,u))
    q=.5*(evaluate(a,f,d,u)+evaluate(b,g,d,u))
    return dict(joint=whole,opponent_total=opp,prompt_total=q,
        opponent_main=whole-q,prompt_main=whole-opp,interaction=q+opp-whole,
        opponent_share=.5*(whole+opp-q),prompt_share=.5*(whole+q-opp))

def audit(task,supplement,rep=16,draws=128):
    data,meta=ppe.load(c.DATA,task)
    raw,details=curves.inputs(c.DATA,task,check_release=False)
    extra=supplement[task]
    assert details['scorers']==meta['models'][:13]
    assert np.array_equal(data['y'],raw['label'])
    s=np.concatenate([data['scores'][:,:,:13],extra],2)
    t=np.concatenate([raw['scores'].transpose(1,2,0),extra],2)
    y=data['y'];gr=data['groups']; n=len(y);ng=meta['prompts']
    des=match.support(y,data['original'])
    pairs=match.alternatives(s,data['length'],des)
    top=t==t.max(1,keepdims=True)
    utility=match.utility(y,t)
    diff=np.zeros((n,16,16))
    for j in range(16):
        for i in range(j):diff[:,i,j]=diff[:,j,i]=c.different(top[:,:,i],top[:,:,j],y)
    design=np.random.default_rng(c.SEED+c.TASKS.index(task))
    design.integers(pairs['n'],size=(c.DRAWS,n)) # advance RNG as in original split
    folds=[design.permutation(ng)%c.FOLDS for _ in range(c.REPEATS)]
    seed=8002600+c.TASKS.index(task)
    rng=np.random.default_rng(seed)
    result={13:{},16:{}}
    for ids in folds:
        for q in range(c.FOLDS):
            test=ids[gr]==q
            train=~test
            d=diff[test].mean(0)
            u=utility[test].mean(0)
            weight=test.sum()/(n*c.REPEATS)
            ng_fit=(ids!=q).sum()
            for r in range(rep):
                # Each file is common across models and both bootstrap rows at
                # fixed file. Each draw of a cluster retains every generator row.
                f=pairs['starts'][train]+rng.integers(pairs['n'][train],size=(2,draws,int(train.sum())))
                tab=pairs['count'][f].astype(np.float32)
                probs=(ids!=q).astype(float)/ng_fit
                count=rng.multinomial(ng_fit,probs,size=(2,draws)).astype(np.float32)[:,:,gr[train]]
                scored=np.einsum('rbt,fbta->rfba',count,tab,optimize=False)
                avg=count@pairs['mean'][train]
                orig=count@pairs['released'][train]
                for m in result:
                    a,b,g,h=c.leader(scored[...,:m]).reshape(4,-1)
                    mean=c.leader(avg[...,:m]);released=c.leader(orig[...,:m])
                    factors=stats(a,b,g,h,d,u)
                    factors.update(mean_prompt=evaluate(*mean,d,u),release_prompt=evaluate(*released,d,u))
                    for k,v in factors.items():
                        result[m].setdefault(k,np.zeros((rep,3)))[r]+=weight*v.mean(0)
                    acc=np.array([u[np.array([a,b,g,h])].mean(),u[mean].mean(),u[released].mean()])
                    result[m].setdefault('accuracy',np.zeros((rep,3)))[r]+=weight*acc
                    result[m].setdefault('averaging_gain',np.zeros((rep,1)))[r]+=weight*(acc[1]-acc[0])
    for m,r in result.items():
        np.testing.assert_allclose(r['joint'],r['opponent_share']+r['prompt_share'],atol=1e-10)
        for k,a in r.items():
            r[k]=dict(mean=a.mean(0).tolist(),mcse=(a.std(0,ddof=1)/np.sqrt(rep)).tolist())
        print(task,m,[(k,[round(100*z,3) for z in r[k]['mean'][:2]])
                      for k in ('joint','opponent_share','prompt_share','mean_prompt','averaging_gain')],flush=True)
    return dict(seed=seed,rep=rep,draws=draws,n=n,groups=ng,models=list(meta['models'][:13])+list(supplement['names']),
                risk_axes=['switch','different_grade','squared_accuracy_difference'],
                accuracy_axes=['random','averaged','released'],results=result)
if __name__=='__main__':
    supplement=leader_transfer.scores()
    for task in sys.argv[1:] or c.TASKS:
        save(Path(os.environ['RANK_PRIVATE'])/f'{task}_joint_risk.json',audit(task,supplement))
