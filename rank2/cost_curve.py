"""Post-reveal paired budget and same-score decisions on fresh MATH panels."""
from pathlib import Path
import sys,os
import numpy as np
from rank2.panel import Panel
from rank2.utility import utility,auc,paired
from rank2.generator_test import source,read,masks,sha,save
from rank2.replay import bank,Bank,MEASURES,FIELDS
from rank2.decision import summarize

CAPS=[96,192,384,768,1536,3072,6144,12288]
SUB=[384,1536,6144]
DENSE=['auc','f2','f4','f8','f16','f32']
FULL=['pair','few','match','cross','early','halveearly','halvepair','halve','blocks','correct','blend']
SMALL=['direct','early','halveearly']
ORDER=DENSE+FULL+[name+str(k) for k in [4,8,16] for name in SMALL]
COMPARE=[('f32','auc'),('f32','f2'),('f32','f8'),('early','pair'),('early','cross'),
         ('early','early8'),('halveearly','halvepair'),('halveearly','early'),('halveearly','pair'),
         ('early','f32'),('halveearly8','halvepair'),('early16','pair'),('early','correct')]

def dense(x):
    # No calls on known homogeneous rows. Every other row reads all unique answers.
    n,t,j=x.s.shape
    assert t==32
    a=auc(x.y,x.s)
    valid=np.isfinite(a[:,0])
    costs=(x.same==np.arange(t)).sum(1)*valid
    v=np.zeros((n,1,len(MEASURES),j));c=np.zeros_like(v,dtype=np.int32)
    for i,z in enumerate([a]+[utility(x.y,x.s,k) for k in [2,4,8,16,32]]):
        v[valid,0,i]=z[valid]
        c[:,0,i]=costs[:,None]
    return Bank(v,c)

def simulate(x,seed,caps,trials,reps,roster=None):
    result={b:[] for b in caps}
    def run(pool,methods):
        for b in caps:
            result[b].append(pool.runs(b,seed+42,trials,methods,roster))
    run(dense(x),MEASURES[:len(DENSE)])
    run(bank(x,32,seed,reps),FULL)
    for k in [4,8,16]:run(bank(x,k,seed,reps),SMALL)
    for b,a in result.items():
        z=np.concatenate(a,axis=2)
        assert z.shape[2:]==(len(ORDER),len(FIELDS))
        assert not np.any(np.ptp(z[:,:,:len(DENSE),1:],axis=2))
        result[b]=z
    return result

def describe(z,u,d):
    # Trials within a fixed half-sample evaluation. Compare each decision with deployment on the other half.
    sel=z[:,:,0];m=u.mean(0);h=d.mean(0)
    methods={}
    for i,name in enumerate(ORDER):
        p=np.bincount(sel[:,i],minlength=len(m))/len(sel)
        info=summarize(p,m,h)
        info.update({f:float(v) for f,v in zip(FIELDS[1:],z[:,i,1:].mean(0))})
        methods[name]=info
    diffs={}
    for r,s in COMPARE:
        a=sel[:,ORDER.index(r)];b=sel[:,ORDER.index(s)]
        gain=m[a]-m[b]
        diffs[r+'-'+s]=dict(gain=gain.mean(),chosen_different=(a!=b).mean(),
            grade_different=h[a,b].mean(),better=(gain>1.e-12).mean(),worse=(gain< -1.e-12).mean())
    return dict(methods=methods,diffs=diffs)

def run(task,seed,out):
    base,_=source()
    p=read(task,base)
    halves=[p.subset(m) for role,m in masks(task,p) if role!='all']
    assert len(halves)==2
    u0=[paired(x.y,x.s,32) for x in halves]
    exact=[dense(x) for x in halves]
    meta=dict(task=task,job=os.environ['SLURM_JOB_ID'],program=sha(Path(__file__)),seed=seed,
       source=base['panels'][task]['meta']['sha256'],models=p.models,units='calls per judge times number of judges',
       folds=[dict(n=len(x.y),mixed=int(np.ptp(x.y,axis=1).sum()),cost=int(ex.costs[:,0,0,:].sum()),
        dense=np.nanmean(auc(x.y,x.s),axis=0).tolist(),utility=u.mean(0).tolist())
        for x,ex,(u,d) in zip(halves,exact,u0)])
    rounds,trials,reps=8,1024,48
    pieces={k:{b:[] for b in CAPS} for k in range(2)}
    for i,x in enumerate(halves):
        for r in range(rounds):
            runs=simulate(x,seed+i*1000+r*100,CAPS,trials,reps)
            for b in CAPS:pieces[i][b].append(runs[b][0])
    meta.update(rounds=rounds,trials=trials,permutations=reps)
    def main(b):
        folds=[describe(np.concatenate(pieces[i][b]),*u0[1-i]) for i in range(2)]
        result={}
        for name in folds[0]['diffs']:
            result[name]={k:np.mean([fold['diffs'][name][k] for fold in folds]) for k in folds[0]['diffs'][name]}
        sub=[[describe(pieces[i][b][r],*u0[1-i]) for i in range(2)] for r in range(rounds)]
        for name in result:
            result[name]['mcse']=np.std([np.mean([a['diffs'][name]['gain'] for a in row]) for row in sub],ddof=1)/np.sqrt(rounds)
        return dict(folds=folds,contrasts=result)
    meta['fixed']={b:main(b) for b in CAPS}
    save(out/(task+'_cost_fixed.json'),meta)
    print(task,'fixed',[(b,*(round(100*meta['fixed'][b]['contrasts'][n]['gain'],3)
          for n in ['f32-auc','early-pair','halveearly-halvepair'])) for b in CAPS],flush=True)
    # Bootstrap both role pools, preserving their two-way use. Each replicate averages several lab draws.
    draws,chunk,inner=1024,128,32
    rng=np.random.default_rng(seed+20000)
    y={b:{r+'-'+s:[] for r,s in COMPARE} for b in SUB}
    for z in range(draws//chunk):
        rosters=[rng.integers(0,len(x.y),(chunk,len(x.y))) for x in halves]
        mu=[u[rosters[i]].mean(1) for i,(u,d) in enumerate(u0)]
        results=[simulate(x,seed+21000+i*1000+z*100,SUB,inner,reps,rosters[i]) for i,x in enumerate(halves)]
        for b in SUB:
            val=sum(mu[1-i][np.arange(chunk)[:,None,None],results[i][b][:,:,:,0]].mean(1)/2 for i in range(2))
            for r,s in COMPARE:y[b][r+'-'+s].extend(val[:,ORDER.index(r)]-val[:,ORDER.index(s)])
    meta.update(boot_draws=draws,boot_inner=inner,boot={b:{key:dict(mean=np.mean(a),sd=np.std(a,ddof=1),
        ci95=np.quantile(a,[.025,.975]).tolist(),ci99=np.quantile(a,[.005,.995]).tolist())
         for key,a in v.items()} for b,v in y.items()})
    save(out/(task+'_cost.json'),meta)
if __name__=='__main__':
    name=sys.argv[1];assert name in ['h6','h7']
    run(name,18260000+100000*int(name[-1]),Path(os.environ['RANK_PRIVATE']))
