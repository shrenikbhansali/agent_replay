"""Counterfactual decomposition on shared slates. Intermediate arms are not budget claims."""
import sys,os,json
from pathlib import Path
import numpy as np
from rank2.decision import PRIMARY,ROOT,K,save,resample
from rank2.replay import MEASURES,bank
from rank2.tournament import lock,intervals
from rank2.utility import utility
ARMS=['pair','mixed','pair4','direct4','early','direct2']
EFFECTS=['eligibility','coverage','credit','stopping','total','credit2','coverage_direct']
CONTRASTS=[(1,0),(2,1),(3,2),(4,3),(4,0),(5,1),(3,5)]
def arms(b,seed,trials,rosters=None):
    def play():
        return b.runs(192,seed,trials,['halvepair','halveearly'],rosters)
    ip,ie=MEASURES.index('pair'),MEASURES.index('early')
    actual=play()
    x=b.costs[:,:,ip]
    y=b.costs[:,:,ie]
    assert np.array_equal(y[:,:,0]>0,(y>0).all(2))
    oldx,oldy=x.copy(),y.copy()
    try:
        for price in [2,4]:
            y[:]=(oldy>0)*price
            x[:]=y
            z=play()
            assert (z[:,:,0,1:]==z[:,:,1,1:]).all()
            if price==2:broad=z
            else:narrow=z
    finally:
        x[:]=oldx;y[:]=oldy
    return np.stack([a[:,:,k] for a,k in [(actual,0),(broad,0),(narrow,0),(narrow,1),(actual,1),(broad,1)]],axis=2)

def metric(p,u):
    # Outer x arm x judge, outer x judge.
    v=(p*u[:,None]).sum(-1)
    changes=np.stack([v[:,i]-v[:,j] for i,j in CONTRASTS],1)
    np.testing.assert_allclose(changes[:,:4].sum(1),changes[:,4],atol=1e-12)
    np.testing.assert_allclose(changes[:,0]+changes[:,5]+changes[:,6]+changes[:,3],changes[:,4],atol=1e-12)
    return v,changes

def run(task,out,outer=128,inner=512):
    x,t,plan=lock(task)
    k=K[task];u=utility(t.y,t.s,k);j=u.shape[1]
    main=json.loads((ROOT/f'rank2/evidence/decision/{task}_main.json').read_text())
    assert main['plan']==plan and main['replicates']==8
    def freqs(a):return np.stack([(a==i).mean(1) for i in range(j)],2)
    obs=[];boot=[];test=[];sizes=[]
    for i in range(8):
        seed=main['seed']+100+10*i
        b=bank(x,k,seed,128)
        a=arms(b,seed+1,4096)
        obs.append(a[0])
        if outer:
            s=main['seed']+3800+i*10
            rng=np.random.default_rng(s)
            rosters=resample(rng,x.strata,outer)
            T=resample(rng,t.strata,outer)
            test.append(u[T].mean(1))
            z=arms(bank(x,k,s+1,128),s+2,inner,rosters)
            boot.append(freqs(z[:,:,:,0]))
            sizes.append(z[:,:,:,2].mean(1))
        print(task,i,flush=True)
    obs=np.stack(obs)
    p=freqs(obs[:,:,:,0])
    val,con=metric(p,u.mean(0)[None])
    for idx,name in [(0,'halvepair'),(4,'halveearly')]:
        row=main['estimates']['192']['methods'][name]
        np.testing.assert_array_equal(p[:,idx].mean(0),row['freq'])
        assert obs[:,:,idx,2].mean()==row['completed']
    ret=dict(task=task,plan=plan,seed=main['seed'],trials=len(obs)*obs.shape[1],
             bootstrap_offset=3800,models=x.models,arms={},effects={},outer=outer*8,inner=inner)
    for i,name in enumerate(ARMS):
        ret['arms'][name]=dict(utility=val[:,i].mean(),n=obs[:,:,i,2].mean(),freq=p[:,i].mean(0).tolist())
    if outer:
        boot=np.concatenate(boot); test=np.concatenate(test)
        bv,bc=metric(boot,test)
        np.savez_compressed(out/f'{task}_coverage.npz',boot=boot,test=test,counts=np.concatenate(sizes),
                            values=bv,contrasts=bc)
    for i,name in enumerate(EFFECTS):
        v=con[:,i]
        ret['effects'][name]=dict(gain=v.mean(),mcse=v.std(ddof=1)/np.sqrt(len(v)),joint=intervals(bc[:,i]) if outer else None)
    assert abs(ret['effects']['total']['gain']-main['realized'])<1.e-11
    return ret

if __name__=='__main__':
    out=Path(os.environ['RANK_PRIVATE'])
    for task in sys.argv[1:]:
        assert task in PRIMARY
        save(out/f'{task}_coverage.json',run(task,out))
