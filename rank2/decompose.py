"""Paired, exploratory mediation contrasts on the exact saved selection experiments."""
import os,json
from pathlib import Path
import numpy as np
from rank2.cost_curve import dense,DENSE,MEASURES,source,read,masks,sha,save,SUB
from rank2.utility import utility
from rank2.acquire import ROOT

def run(name,base):
    f=ROOT/'rank2/evidence/generators'/f'{name}_cost.json'
    ref=json.loads(f.read_text());seed=ref['seed']
    p=read(name,base)
    halves=[p.subset(m) for role,m in masks(name,p) if role!='all']
    scores=[dense(x) for x in halves]
    u=[utility(x.y,x.s,32) for x in halves]
    assert len(u)==2
    orig=ref['fixed'];B=ref['boot_draws'];inner=ref['boot_inner'];n=128
    rng=np.random.default_rng(seed+20000)
    def block(z,b,rosters=None):
        parts=[]
        for i,m in enumerate(scores):
            a=m.runs(b,seed+42+i*1000+z*100+(21000 if rosters else 0),
                       inner if rosters else ref['trials'],MEASURES[:len(DENSE)],rosters[i] if rosters else None)
            assert not np.any(np.ptp(a[:,:,:,1:],axis=2))
            mu=u[1-i][rosters[1-i]].mean(1) if rosters else u[1-i].mean(0)[None]
            parts.append(mu[np.arange(len(a))[:,None,None],a[:,:,:,0]].mean(1))
        return (parts[0]+parts[1])/2
    boot={b:[] for b in SUB}
    for z in range(B//n):
        rosters=[rng.integers(0,len(x.y),(n,len(x.y))) for x in halves]
        for b in SUB:boot[b].append(block(z,b,rosters))
    out={}
    for b in SUB:
        point=np.concatenate([block(z,b) for z in range(ref['rounds'])])
        y=np.concatenate(boot[b]);assert y.shape==(B,len(DENSE))
        for i,a in enumerate(DENSE):
            assert abs(point[:,i].mean()-np.mean([v['methods'][a]['utility'] for v in orig[str(b)]['folds']]))<1.e-12
        contrasts={}
        for i,a in enumerate(DENSE):
            for j,c in enumerate(DENSE[:i]):
                d=y[:,i]-y[:,j]
                key=a+'-'+c
                v=np.quantile(d,[.025,.975])
                if key in ref['boot'][str(b)]:
                    assert np.allclose(v,ref['boot'][str(b)][key]['ci95'],rtol=0,atol=1e-12)
                contrasts[key]=dict(pp=100*(point[:,i]-point[:,j]).mean(),ci95_pp=(v*100).tolist(),
                    bootstrap_mean_pp=100*d.mean(),sd_pp=100*d.std(ddof=1))
        out[b]=contrasts
        print(name,b,'budget times judge count',len(p.models)*b)
        for key in ['f2-auc','f32-f2','f32-f8','f32-auc']:
            r=contrasts[key]
            print(key,*(round(x,3) for x in [r['pp'],*r['ci95_pp']]))
    return dict(ref=sha(f),seed=seed,task=name,boot=B,labs=inner,records=out)
if __name__=='__main__':
    base,_=source()
    save(Path(os.environ['RANK_PRIVATE'])/'decompose.json',dict(job=os.environ['SLURM_JOB_ID'],
        code=sha(Path(__file__)),tasks={n:run(n,base) for n in ['h7','h6']}))
