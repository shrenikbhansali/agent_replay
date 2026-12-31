"""Development test of the small-noise explanation, with a discrete-law control."""
import os,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import ppe,curves,crossfit as c,match
from rank2.decision import save
from rank2.ppe_sources import stats

LEVELS=np.exp2(-np.arange(6))
def main(task,reps=16,D=256):
    x,meta=ppe.load(c.DATA,task)
    raw,info=curves.inputs(c.DATA,task,check_release=False)
    assert info['scorers']==meta['models'][:13]
    s=raw['scores'].transpose(1,2,0);y=x['y'];groups=x['groups'];ng=meta['prompts']
    utility=match.utility(y,s)
    top=s==s.max(1,keepdims=True)
    d=np.zeros((len(s),13,13))
    for j in range(13):
        for i in range(j):d[:,i,j]=d[:,j,i]=c.different(top[:,:,i],top[:,:,j],y)
    p=match.alternatives(x['scores'][:,:,:13],x['length'],match.support(y,x['original']))
    design=np.random.default_rng(c.SEED+c.TASKS.index(task))
    design.integers(p['n'],size=(c.DRAWS,len(y)))
    seed=7202600+c.TASKS.index(task)
    rng=np.random.default_rng(seed)
    tables=defaultdict(lambda:defaultdict(lambda:np.zeros((reps,len(LEVELS)))))
    means=p['mean'].astype(float)
    assert np.allclose(means,np.add.reduceat(p['count'].astype(float),p['starts'],axis=0)/p['n'][:,None])
    for repeat in range(c.REPEATS):
        parts=design.permutation(ng)%c.FOLDS
        for q in range(c.FOLDS):
            test=parts[groups]==q
            train=~test
            diff=d[test].mean(0);u=utility[test].mean(0)
            mass=test.sum()/(len(test)*c.REPEATS)
            prob=(parts!=q).astype(float);num=int(prob.sum());prob/=num
            seq=groups[train]
            for r in range(reps):
                picks=p['starts'][train]+rng.integers(p['n'][train],size=(2,D,train.sum()))
                scores=p['count'][picks].astype(float)
                for style in ['exponential','bootstrap','fixed']:
                    if style=='bootstrap':
                        w=rng.multinomial(num,prob,size=(2,D)).astype(float)[:,:,seq]
                    elif style=='exponential':
                        w=rng.exponential(size=(2,D,ng))[:,:,seq]
                    else:
                        # When conditioning on fixed prompts, no independent
                        # prompt redraw is needed. Use both file draws once.
                        w=np.ones((1,D,len(seq)))
                    avg=w@means[train]
                    center=c.leader(avg)
                    value=tables[style]
                    if style=='fixed':rawscore=scores.sum(2)[None]
                    else:rawscore=np.einsum('rbt,fbta->rfba',w,scores,optimize=False)
                    delta=rawscore-avg[:,None]
                    base_tie=(avg>=avg.max(-1,keepdims=True)-1.e-10).sum(-1)>1
                    value['center_tie'][r]+=mass*base_tie.mean()
                    for h,scale in enumerate(LEVELS):
                        draw=avg[:,None]+scale*delta
                        ids=c.leader(draw)
                        if style=='fixed':
                            a,b=ids[0]
                            value['opponent_total'][r,h]+=mass*(a!=b).mean()
                            value['grade'][r,h]+=mass*diff[a,b].mean()
                        else:
                            a,b,g,f=ids.reshape(4,-1)
                            risk=stats(a,b,g,f,diff,u)
                            for z in ('opponent_total','opponent_main','joint','interaction'):
                                value[z][r,h]+=mass*risk[z][:,0].mean()
                            value['grade'][r,h]+=mass*risk['opponent_total'][:,1].mean()
                        gain=u[center[:,None]]-u[ids]
                        value['gain'][r,h]+=mass*gain.mean()
                        value['absolute_gain'][r,h]+=mass*np.abs(gain).mean()
                        value['tied'][r,h]+=mass*((draw>=draw.max(-1,keepdims=True)-1.e-10).sum(-1)>1).mean()
        if repeat%5==4:print(task,'finished',repeat+1,flush=True)
    out={}
    for style,values in tables.items():
        out[style]={key:dict(mean=results.mean(0).tolist(),
                    mcse=(results.std(0,ddof=1)/np.sqrt(reps)).tolist()) for key,results in values.items()}
        print(task,style,[(k,np.round(100*values[k].mean(0),4).tolist()) for k in ('opponent_total','gain')])
    save(Path(os.environ['RANK_PRIVATE'])/f'{task}_scale.json',dict(task=task,seed=seed,
        reps=reps,draws=D,levels=LEVELS.tolist(),results=out))
if __name__=='__main__':main(sys.argv[1])
