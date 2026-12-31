"""Choose a judge after seeing a new translation system's scores but no human grade."""
import json,os
from pathlib import Path
import numpy as np
from rank2.mt_data import samples,SEL,ROOT,sha
from rank2.mt_eval import top,group_weights,normalize,Evaluation,choose
from rank2.mt_admission import IDS,check_admission,RULES
from rank2.mt_lock import verify
from rank2.decision import save
PLAN=ROOT/'prereg/rank2_mt_incoming.md'
LOCK=ROOT/'prereg/rank2_mt_incoming.json'
B=4096;SEED=2026123103

def regret(c,q,w,p):
    """Maximum attainable regret on the selection array, shared unknown grades."""
    return c-c@p + w@np.maximum(0,q-(q@p)[:,None])

def mix(c,q,w):
    from scipy.sparse import coo_matrix
    from scipy.optimize import linprog
    # Variables p, r, h_l,i. h_l,i >= q_il - q_i p, h_l,i >= 0.
    # r + c p >= c_l + sum_i w_i h_l,i for every l.
    n,j=q.shape
    nc=j+1+j*n
    def lp(m):
        row=[];col=[];data=[]
        def add(a,b,k):
            A,B,K=np.broadcast_arrays(a,b,k)
            row.extend(A.ravel());col.extend(B.ravel());data.extend(K.ravel())
        a=np.arange(j);gi=np.arange(n)
        base=j+1+a[:,None]*n+gi
        add(a[:,None],a[None,:],-c)
        add(a,j,-1.)
        add(a[:,None],base,w)
        idx=base-1
        add(idx,base,-1.)
        add(idx[:,:,None],a[None,None,:],-q)
        g=coo_matrix((data,(row,col)),shape=(j+j*n,nc)).tocsr()
        eq=coo_matrix((np.ones(j),(np.zeros(j),a)),shape=(1,nc)).tocsr()
        b=np.r_[-c,-q.T.ravel()];f=np.zeros(nc);f[j]=1.
        z=linprog(f,A_ub=g,b_ub=b,A_eq=eq,b_eq=[1.],bounds=(0,1),method=m,
            options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        if not z.success:return None
        p=normalize(np.clip(z.x[:j],0,1))
        # Independent weak-dual evaluation with a box correction.
        u=np.minimum(0,z.ineqlin.marginals);v=z.eqlin.marginals
        floor=float(u@b+v[0]+np.minimum(f-g.T@u-eq.T@v,0).sum())
        upper=float(max(regret(c,q,w,p)))
        assert -1e-9<=upper-floor<2e-6 and abs(z.fun-upper)<2.e-6
        return p,upper,floor
    for m in ('highs-ds','highs-ipm'):
        z=lp(m)
        if z:return z
    raise ArithmeticError('no solution to the mixed decision problem')

def percentile(s):
    t=s.shape[1]
    low=(s[:,:,None,:]>s[:,None,:,:]).sum(2)
    same=(s[:,:,None,:]==s[:,None,:,:]).sum(2)
    return (low+.5*(same-1))/(t-1)

def impute(r,y,h,w):
    n,t,j=r.shape
    f=np.concatenate([np.ones((n,t,1)),r,r*r],2)
    x=f[:,h].reshape(-1,1+2*j)
    wx=x.T*np.repeat(w/(t-1),t-1)
    beta=np.linalg.solve(wx@x+np.diag([0]+[.001]*(2*j)),wx@y.ravel())
    return np.clip((f[:,~h]@beta).ravel(),0,1)

def incomplete(s,human,w,slot):
    # Delete the missing label before any grade access or fit. Scores remain available.
    n,t,j=s.shape
    h=np.arange(t)!=slot
    y=human[:,h]/100.
    assert np.isfinite(y).all() and np.all((0<=y)&(y<=1))
    a=top(s);q=a[:,slot]
    c=w@np.einsum('it,itj->ij',y,a[:,h])
    assert np.all(c>=0) and np.all(c+w@q<=1+1.e-12)
    percent=percentile(s)
    r=percent.mean(2)
    dist=np.abs(r[:,h]-r[:,~h])
    nearest=dist<=dist.min(1,keepdims=True)+1.e-12
    proxy={'Lower':np.zeros(n),'Mid':np.full(n,.5),'Mean':y.mean(1),
           'Consensus':(nearest*y).sum(1)/nearest.sum(1),'Ridge':impute(percent,y,h,w)}
    v={key:c+(w*value)@q for key,value in proxy.items()}
    mat=np.stack([regret(c,q,w,p) for p in np.eye(j)])
    assert np.max(np.abs(mat.diagonal()))<1e-12
    v['Robust']=-mat.max(1)
    v['Avoid']=-w@q
    return v,c,q,mat

def policy(d,slot,omit,w):
    a=incomplete(d.scores,d.grade(),w,slot)
    y=d.grade();y[:,slot]=np.nan
    b=incomplete(d.scores,y,w,slot)
    for u,v in zip(a[1:],b[1:]):np.testing.assert_array_equal(u,v)
    for k in a[0]:np.testing.assert_array_equal(a[0][k],b[0][k])
    v,c,q,mat=a
    select={k:int(choose(x)) for k,x in v.items()}
    select.update(omit['choice'])
    p,hi,lo=mix(c,q,w)
    assert hi<=min(mat.max(1))+1.e-7
    r=np.sort(omit['scores']['Pair'])
    h=select['Pair']
    alert=dict(negative_margin=r[-2]-r[-1],exposure=w@q[:,h],
        possible_drop=omit['scores']['Full'][h]-100*c[h])
    return dict(choice=select,estimates={k:x.tolist() for k,x in v.items()},
        robust_regret=100*mat.max(1),exposure=w@q,mixed=p.tolist(),mixed_hi=100*hi,
        mixed_lo=100*lo,alert=alert)

def bho(d,idx):
    s=np.delete(d.scores,idx,1);y=np.delete(d.grade(),idx,1)
    e=Evaluation(s,y)
    groups,ix=np.unique(d.groups,return_inverse=True)
    rnd=np.random.default_rng(SEED).exponential(size=(B,len(groups)))
    w=group_weights(d.groups)
    weights=normalize(w[None]*rnd[:,ix])
    v,_=e.fit(weights)
    picks=np.column_stack([choose(v[k]) for k in RULES])
    def fits(y,w):
        score,_=Evaluation(s,y).fit(w[None])
        return {k:int(choose(score[k])[0]) for k in RULES}
    fixed=dict(segment=fits(y,np.ones(len(y))/len(y)))
    for i in (1,2):fixed['rater'+str(i)]=fits(np.delete(d.grade(i),idx,1),w)
    return dict(draws=B,seed=SEED,rules=RULES,fixed=fixed,
        freq={k:(np.bincount(picks[:,a],minlength=len(d.models))/B).tolist() for a,k in enumerate(RULES)},
        pair_full_joint=(np.bincount(picks[:,0]*len(d.models)+picks[:,-1],
        minlength=len(d.models)**2).reshape(len(d.models),-1)/B).tolist()),picks

def run():
    base=verify();omit=check_admission()['panels']
    out=Path(os.environ['RANK_PRIVATE'])
    z=dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),plan=sha(PLAN),
           selection=sha(SEL),ids=sha(IDS),panels={})
    for d in samples('select'):
        if d.key not in omit:continue
        assert d.fingerprint()==base['panels'][d.key]['fingerprint']
        w=group_weights(d.groups);r={}
        for slot,s in enumerate(d.systems):
            a=policy(d,slot,omit[d.key]['omit'][s],w)
            for k in ('exposure','robust_regret'):a[k]=a[k].tolist()
            r[s]=a
        z['panels'][d.key]=r
        if d.lp=='en-bho_IN':
            note,index=bho(d,d.systems.index('Shy'))
            z['bho']=note
            np.save(out/'bho.npy',index,allow_pickle=False)
            z['bho']['bank']=sha(out/'bho.npy')
            print('Bhojpuri',r['Shy']['choice'],note['freq'])
        print('completed',d.lp,len(r),flush=True)
    assert len(z['panels'])==14
    save(out/LOCK.name,z)
if __name__=='__main__':run()
