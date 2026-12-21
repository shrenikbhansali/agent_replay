"""Study 283. Profile out shared corrections and an episodic residual store, then form scalar lessons."""
import numpy as np,sys
from archive_fit import Factor,similarity,norm2,lse
from agent_signals import problem,inputs
from graph_engine import AREACODES,scores
from graph_store import OUT,recover,logfile,sha,read,write
from scipy.special import logsumexp
BUDGETS={'none':(0.,0.),'shared':(1.,0.),'memory':(0.,4.),'both':(1.,4.),'wide':(1.,16.)}
MODES=('node','typed_tree')
def probabilities(t,cases,n):
    # Null comparison has logit zero. Exclusive sums avoid loss of precision when f rounds to one.
    start=np.bincount(cases,minlength=n).cumsum()
    assert np.all(np.diff(cases)>=0)
    other=np.zeros_like(t)
    for i,j in zip(np.r_[0,start[:-1]],start):
        if j-i<2:continue
        left=np.logaddexp.accumulate(np.r_[0.,t[i:j-1]])
        right=np.logaddexp.accumulate(np.r_[-np.inf,t[i+1:j][::-1]])[::-1]
        other[i:j]=np.logaddexp(left,right)
    lp=t-np.logaddexp(t,other)
    lc=other-np.logaddexp(t,other)
    assert np.all(np.isfinite(lp+lc))and np.allclose(np.logaddexp(lp,lc),0)
    return lp,lc
def upper(delta,lp,lc,T=1.,rate=2.):
    return float((T/rate)*np.logaddexp(lc,lp+rate*delta/T).sum())
def fit_anchor(fac,gaps,H,M,T):
    q=fac.solve(gaps,H,M,tau=T,kind='lse')
    corrected=gaps-fac.contrasts(q.read(fac.K))
    lp,lc=probabilities(corrected/T,fac.p.cases,fac.n)
    free,f=lse(corrected,fac.p.cases,fac.n,T)
    assert np.allclose(np.exp(lp),f)
    value=free/fac.n+.5*(q.stats['hilbert']+q.stats['shared'])
    assert np.isclose(q.stats['replay'],value)
    return q,lp,lc,corrected
def distribution(p,lp,mix=.8):
    assert 0<=mix<1.
    w=p.within()
    f=np.exp(lp-logsumexp(lp))
    q=mix*f+(1-mix)*w/w.sum()
    assert np.isclose(q.sum(),1)and min(q)>0
    return q
def plan(fac,raw,cfg,H,M,T,seed,count,batch,margin=.5,mix=.8):
    p=fac.p
    h=p.gaps(raw,margin)
    sol,lp,lc,z=fit_anchor(fac,h,H,M,T)
    q=distribution(p,lp,mix)
    rng=np.random.default_rng(seed)
    ii=rng.choice(len(q),size=(count,batch),p=q)
    meta=np.column_stack([h-margin,lp,lc,1/(q*fac.n),z])
    rows=[dict(mode=p.mode,pairs=[p.pairs[j]for j in which],params=meta[which].tolist(),idx=which.tolist(),tau=T)for which in ii]
    stats=dict(**sol.stats,config=cfg,mode=p.mode,expected=float(np.sum(np.exp(lp))/fac.n),
            init=float((meta[ii,3]*np.exp(lp[ii])).mean()),minp=float(q.min()),maxp=float(q.max()),
            unique=np.unique(ii).size,used=np.unique(p.cases[ii]).size,delta=float(np.max(abs(np.exp(lp)-sol.flow))))
    return rows,stats
def schedule(fac,raw,config,seed,steps=96,batch=16,tau=.3):
    H,M=BUDGETS[config]
    batches=[None]*steps;stats=[]
    assert steps%2==0
    for j,mode in enumerate(MODES):
        batches[j::2],st=plan(fac[mode],raw,config,H,M,tau,seed+j*7829,steps//2,batch)
        stats.append(st)
    return batches,stats
def key(m,a,config,seed):return f'{m}_{a}_{config}_{seed}'
def path(m,a,config,seed):return OUT/f'profile283_{key(m,a,config,seed)}.json'
def setup(bs,plans):
    K=similarity(bs,plans,[])[0]
    return {mode:Factor(problem(bs,plans,mode),K)for mode in MODES}
def initialize(m,a,seeds):
    area=AREACODES[a];bs=inputs(area,('stream',));plans=recover(m,a,'both')
    source=logfile(m,a,'both')
    table=scores(m,area)
    raw={u:table['stream',u]for u in plans}
    f=setup(bs,plans)
    for cfg in BUDGETS:
        for seed in seeds:
            batches,stats=schedule(f,raw,cfg,seed)
            for entry in stats:
                print(m,a,cfg,seed,entry['mode'],entry['n'],entry['unique'],entry['used'],
                    *[round(entry[k],6)for k in ('prim','gap','expected','init','delta')],flush=True)
            data=dict(model=m,area=a,config=cfg,seed=seed,log=sha(source),steps=96,batch=16,stats=stats,batches=batches)
            write(path(m,a,cfg,seed),data)
def check():
    rng=np.random.default_rng(283)
    seen=0
    for n in range(1,50):
        for temp in [.1,.3,1.,8.]:
            c=np.repeat(np.arange(n),rng.integers(0,18,n))
            t=rng.normal(size=len(c))*2.
            if not len(c):continue
            lp,lc=probabilities(t/temp,c,n)
            a,f=lse(t,c,n,temp)
            assert np.allclose(f,np.exp(lp))and np.allclose(1-f,np.exp(lc))
            for scale in [.001,.1,1,20,400]:
                delta=rng.normal(size=len(c))*scale
                actual=lse(t+delta,c,n,temp)[0]-a
                bound=upper(delta,lp,lc,temp)
                assert bound>=actual-1e-7
                for u in [abs(delta),-abs(delta)]:
                    assert upper(u,lp,lc,temp,1.)>=lse(t+u,c,n,temp)[0]-a-1e-7
                eps=1.e-5/max(1.,scale)
                der=(upper(eps*delta,lp,lc,temp)-upper(-eps*delta,lp,lc,temp))/(2*eps)
                assert np.isclose(der,f@delta,atol=.001,rtol=1e-6)
                seen+=1
    for t in (.01,.5,1.,5.,350.):
        v=np.array([t,-t]);lp=lc=np.full(2,-np.log(2.))
        actual=logsumexp(v)-np.log(2.)
        assert np.isclose(upper(v,lp,lc),actual)
        for rate in (1.,1.5,1.999):assert upper(v,lp,lc,rate=rate)<actual
    print('verified scalar envelope and derivative for',seen,'randomized settings and sharp two-action equality',flush=True)
if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        for m in sys.argv[1]:
            for a in sys.argv[2]:initialize('olmo'+m,a,list(map(int,sys.argv[3:]))or [279])

