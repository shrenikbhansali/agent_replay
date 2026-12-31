"""Exact variances and finite-table adoption audits for History versus Pair."""
import json,os,sys
from pathlib import Path
from math import comb,log,sqrt
import numpy as np
from rank2.identity_data import read,ROOT,DIR,SOURCES,LOCK,sha
from rank2.identity_verify import proof,TARGET
from rank2.identity_assess import strata
from rank2.mt_eval import top
from rank2.decision import save

CAPS=(8,16,32,64)
SEED=2026123163
DRAWS=8192
PLAN=ROOT/'prereg/rank2_identity_details.md'
METHODS=['Direct','Disagreement','AnyPair','WithH','Single']
def design(y,w,p,h):
    """All probabilities refer to individual draws with replacement."""
    n,t=y.shape
    assert y.min()>=0 and y.max()<=1 and np.allclose(p.sum(1),1.)
    assert np.all(w>0) and abs(w.sum()-1)<1.e-10
    mass=w[:,None]*p
    c=mass.copy();c[:,h]-=w
    diff=y-y[:,h,None]
    D=float(np.sum(c*y))
    valid=np.arange(t)!=h
    rho=float(mass[:,valid].sum())
    assert abs(rho-.5*abs(c).sum())<1.e-12
    x=(diff*p)[:,valid]
    u=np.broadcast_to(w[:,None],x.shape)
    def record(weights,points,cost):
        weights=weights.ravel();points=points.ravel()
        if abs(weights.sum())<1.e-12:
            assert rho==0
            return np.ones(1),np.zeros(1),cost
        weights=weights/weights.sum()
        assert abs(weights@points-D)<1.e-10
        ok=weights>0
        return weights[ok],points[ok],cost
    C=comb(t,2)
    return D,rho,int((c!=0.).sum()),dict(
        Direct=record(mass,diff,2),
        Disagreement=record(mass[:,valid],rho*diff[:,valid],2),
        AnyPair=record(np.r_[u.ravel()/C,1-2/t],np.r_[C*x.ravel(),0],2),
        WithH=record(u,(t-1)*x,2),
        Single=record(abs(c),rho*np.sign(c)*(2*y-1),1))

def summary(gain,r):
    return dict(adoption=float(r),overHistory=100*gain*r,regret=100*(max(gain,0)-gain*r),
                wrong=float((1-r if gain>0 else r) if abs(gain)>1.e-12 else 0))
def simulate(y,w,p,h,rng,draws=DRAWS):
    true,rho,cost,rules=design(y,w,p,h)
    out={b:{} for b in CAPS}
    sd={}
    for k,(u,x,paid) in rules.items():
        assert abs(u.sum()-1.)<1.e-10
        var=float(u@((x-true)**2))
        sd[k]=var
        samples=rng.choice(x,size=(draws,max(CAPS)//paid),replace=True,p=u)
        for b in CAPS:
            n=b//paid;z=samples[:,:n]
            val=z.mean(1)
            r=float(np.mean(val>1.e-12))
            err=100*sqrt(var/n)
            out[b][k]=dict(**summary(true,r),sd=err,sim_sd=float(val.std()*100),
                            absolute=float(abs(val-true).mean()*100))
            if k=='Disagreement':
                d=z/rho if rho>0 else z
                bound=d.mean(1)-sqrt(2*log(20.)/n)
                test=sum((1+r*d).prod(1) for r in [.25,.5,.75,1.])/4
                for name,passes in [('Hoeffding',bound>0),('Mixture',test>20.)]:
                    out[b][name]=summary(true,float(passes.mean()))
    gap=sd['Direct']-sd['Disagreement']
    assert gap>=-1.e-10 and abs(gap-(1.-rho)*(sd['Direct']+true**2))<1.e-10
    return dict(true=100*true,rho=rho,census=cost,results=out,variance=sd)

def synthetic():
    rng=np.random.default_rng(87351)
    for i in range(10):
        y=rng.integers(0,2,size=(10,8)).astype(float)
        p=top(rng.integers(0,3,size=(10,8,1)))[:,:,0]
        w=rng.exponential(size=10);w/=w.sum()
        if i==0:p[:]=np.eye(8)[0]
        if i==1:p[:]=np.eye(8)[1]
        report=simulate(y,w,p,0,rng,draws=100)
        assert abs(report['true']-100*((w[:,None]*p*y).sum()-w@y[:,0]))<1.e-8
    print('PASS synthetic audit',i+1)
def main():
    proof()
    rng=np.random.default_rng(SEED)
    panels={}
    for source in SOURCES:
        chosen=json.loads(LOCK[source].read_text())['panels']
        for key,(a,b) in sorted(read(source,True).items()):
            z=chosen[key]
            assert dict(b.desc(),labels=None)==z['future']
            j=z['choices']['Pair'];h=z['system']
            p=top(b.scores[:,:,[j]])[:,:,0]
            panels[key]=dict(task=b.task,**simulate(b.y,b.w,p,h,rng))
    combined={}
    for name,amount in strata(panels).items():
        v=np.array(list(amount.values()));v/=v.sum()
        rows=[panels[k] for k in amount]
        agg={}
        for b in CAPS:
            z={}
            for k in METHODS+['Hoeffding','Mixture']:
                d=[r['results'][b][k] for r in rows]
                z[k]={m:float(v@np.array([x[m] for x in d])) for m in d[0]}
            agg[b]=dict(results=z,within_budget=sum(int(x['census']<=b) for x in rows))
        combined[name]=dict(caps=agg,n=len(rows),advantage=float(v@[z['true'] for z in rows]),
            loss10=sum(x['true']< -10. for x in rows),gain10=sum(x['true']>10. for x in rows),
            overH_perfect=float(v@[max(0.,z['true']) for z in rows]))
    z=dict(job=os.environ['SLURM_JOB_ID'],seed=SEED,draws=DRAWS,code=sha(Path(__file__)),
        plan=sha(PLAN),proof=sha(TARGET),summary=combined,panels=panels)
    save(Path(os.environ['RANK_PRIVATE'])/'identity_budget.json',z)
    print('PASS',len(panels))
if __name__=='__main__':
    if sys.argv[1:]==['test']:synthetic()
    else:main()
