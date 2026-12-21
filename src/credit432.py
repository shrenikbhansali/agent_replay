"""Choose a rule to finish a finite queue. No call to the verifier, including on pending requests."""
from rule432 import ROOT,OUT,sha,read,write,record,decisions,load,PRIMARY
from split432 import WAYS,SEEDS,SIZES
from pending431 import batch,simultaneous
from querystats import csvfile
from pathlib import Path
from types import SimpleNamespace as NS
from fractions import Fraction
import numpy as np,os,secrets,itertools,sys
VAULT=ROOT/'.bench'/'pending432'
DIR=OUT/'elections'
CELLS=tuple(itertools.product(SIZES,SEEDS,WAYS))
REF='plurality'
def marks():
    return {p:sha(ROOT/'src'/p)for p in ('credit432.py','pending431.py','reject422.py','rule432.py','log432.py','querystats.py')}|{
        'holdout_scale':sha(ROOT/'notes'/'432_scale_fix.md')}
def name(s,k,w):return f'{s}_{k}_{w}'
def locked():
    out={}
    for s,k,w in CELLS:
        b=load(k,w);r=decisions(s,k,w,b)
        assert r['ids']==[u for u in b.ids if len(b.ms[u]['pair'])==2]
        assert r['train']==[u for u in r['ids']if u in b.A]
        assert set(r['deploy'])==set(r['cv'])and PRIMARY in r['deploy']and not any(r['deploy'][REF])
        assert all(len(v)==len(r['ids'])and set(v)<={0,1}for v in r['deploy'].values())
        assert all(len(v)==len(r['train'])and set(v)<={0,1}for v in r['cv'].values())
        out[name(s,k,w)]=sha(record(s,k,w))
    assert len(out)==12
    return out
def receipts():
    return {str(k):sha(VAULT/str(k)/'receipt.json')for k in SEEDS}
def pilot(b,k,w):
    f=VAULT/str(k);rec=read(f/'receipt.json')
    assert rec['study']==432 and rec['run']==k and rec['src']=={p:sha(ROOT/'src'/p)for p in ('log432.py','log423.py')}
    assert rec['rel'][w]==b.release and sha(f/'tape.json')==rec['tape']and sha(f/'pilot.json')==rec['pilot']
    J=read(f/'tape.json');rows=read(f/'pilot.json')
    assert list(J)==[u for u in b.U if len(b.ms[u]['pair'])==2] and len(J)==3605
    assert all(j in (-1,0,1)and h in (0,1)for j,h in J.values())
    assert [u for u,i,y in rows]==[u for u in b.U if b.ms[u]['pair']and J.get(u,[0])[0]>=0]
    assert all(i==b.ms[u]['pair'][J.get(u,[0])[0]]and y in (0,1)for u,i,y in rows)
    assert {u:i for u,i,y in rows if y and(w=='all'or not J.get(u,[0,0])[1])}==b.A
    return J,rows
def group(s,k,w):
    b=load(k,w);r=decisions(s,k,w,b)
    J,L=pilot(b,k,w)
    # Coordinates in deployment order for the entire finite trial, before development.
    keys=list(J);n=len(keys)
    assert keys==r['ids'][:n]
    log={u:(i,y)for u,i,y in L}
    idx=np.array([pair[0]for pair in J.values()],int)
    held=np.array([bool(pair[1])for pair in J.values()])
    y=np.array([log.get(u,(-1,-1))[1]for u in keys])
    P=np.array([u in b.A for u in keys]);T=idx<0
    assert np.array_equal(T,y<0)
    assert np.array_equal(P,y==1 if w=='all'else (y==1)&~held)
    assert r['train']==[u for u in keys if u in b.A]
    if w=='all':
        eligible=~P
        votes=idx[eligible]
        assert (y[eligible&~T]==0).all()
    else:
        eligible=held|T
        # Recode a positive validation as a rejection of the other action.
        votes=np.where(T,-1,np.where(y==0,idx,1-idx))[eligible]
    assert not (eligible&P).any()and np.array_equal(votes<0,T[eligible])
    return NS(s=s,k=k,w=w,b=b,r=r,J=J,L=L,n=n,idx=idx,y=y,P=P,T=T,eligible=eligible,votes=votes)
def decide(g,seed):
    r=g.r
    keys=list(r['deploy']);assert keys[0]==REF
    V=np.stack([r['deploy'][name]for name in keys],axis=1).astype(int)[:g.n]
    cv=np.stack([r['cv'][name]for name in keys],axis=1).astype(int)
    pred=V[g.eligible];obs=g.votes
    pscore=batch(pred,obs)
    adj=simultaneous(pred,obs,seed=seed,draws=50000)
    # The holdout excludes all retained training attempts. Its eligible validation and
    # pending rows have the same conditional symmetry bound as the main design.
    actual=(2*g.idx[g.P]-1)
    train=actual@V[g.P];cross=actual@cv
    # Absolute-value prediction uses the pending count as baseline in the main experiment.
    # On validation the outcome alone supplies an unbiased inverse-probability prediction.
    pilot=np.flatnonzero(obs>=0);K=int(g.T.sum())
    if g.w=='all':
        absolute=K-(pred[pilot]==obs[pilot,None]).sum(0)
    else:
        success=g.y[g.eligible][pilot]
        chosen=g.idx[g.eligible][pilot]
        # At the task level, the centered estimator uses 1/2 per pending and
        # two times the centered reward for each validation match.
        absolute=K*.5+((pred[pilot]==chosen[:,None])*(2*success-1)[:,None]).sum(0)
    signals={};M=len(keys)-1
    for j,key in enumerate(keys):
        y=pscore[j]
        assert int(absolute[j]-absolute[0])==y['s']
        E=y['s'];flip=V[:,j].astype(bool)
        assert y['d']==int(sum(flip&g.eligible)) and y['k']==int(sum(flip&g.T))
        signals[key]=dict(size=g.s,seed=g.k,way=g.w,arm=key,**y,pending=K,estimate_rate=E/(K+1),
            est_abs=float(absolute[j]),sim=float(adj[j]),bonf=min(1.,y['p']*M),
            train=int(train[j]),cv=int(cross[j]),positives=len(g.b.A),paired=int(g.P.sum()))
    main=signals[PRIMARY]
    assert main['approve']==int(main['p']<=.05)
    elected={'always':PRIMARY,'base':REF,'safety':PRIMARY if main['approve']else REF}
    elected.update({k:PRIMARY if main[q]>0 else REF for k,q in [('point','s'),('positive','cv'),('insample','train')]})
    for tag,measure in [('maxpoint','s'),('maxtrain','train'),('maxcv','cv')]:
        elected[tag]=max(keys,key=lambda k:signals[k][measure])
    for tag in ('bonf','sim'):
        eligible=[k for k in keys if k==REF or signals[k][tag]<=.05]
        elected[tag]=max(eligible,key=lambda k:signals[k]['s'])
    return list(signals.values()),elected
def compute(seeds):
    out=[];votes={}
    for s,k,w in CELLS:
        g=group(s,k,w)
        key=name(s,k,w);r,C=decide(g,seeds[key]);out+=r;votes[key]=C
        row=next(d for d in r if d['arm']==PRIMARY)
        print('forecast',s,k,w,len(r),[row[f]for f in ('pending','d','k','s','low','high','p')],C,flush=True)
    return out,votes
def run():
    from order434 import sealed
    rank_proof=sealed()
    os.umask(0o077)
    checks=locked()
    DIR.mkdir(exist_ok=True);p=DIR/'mc.json'
    assert not (DIR/'decided.json').exists()
    if p.exists():
        assert read(p)['checks']==checks
        seeds=read(p)['seeds']
    else:
        seeds={name(*c):secrets.randbits(64)for c in CELLS}
        write(p,dict(checks=checks,seeds=seeds))
    rows,elected=compute(seeds)
    file=DIR/'predictions.csv'
    csvfile(file,rows)
    print('sealed',len(rows),write(DIR/'decided.json',dict(src=marks(),posts=checks,receipts=receipts(),order=rank_proof,
        seeds=sha(p),predicted=sha(file),elected=elected)),flush=True)
if __name__=='__main__':run()

