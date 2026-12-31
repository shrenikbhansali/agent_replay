"""Development panel. Reproduce selection with additional models, quantify MC error.

Also evaluate the *different* complete balanced-list experiment in rotation.py.
Reads private caches through the original pinned verifiers. Exports aggregates only.
"""
from itertools import combinations
import os, json, zipfile
from pathlib import Path
import numpy as np
import crossfit as c, match, ppe, curves
from v4 import leader_transfer
from rank2 import rotation
from rank2.acquire import ROOT

def jac(results):
    """File-level jackknife, using leave-one-out differences of the U-statistic."""
    n=len(results)
    assert n==c.DRAWS
    return np.sqrt((n-1)*np.var(results,axis=0)).tolist()

def cross(task,x,scores,utility_scores,design):
    y=x['y']
    n,_,m=scores.shape
    models=m
    top=utility_scores==utility_scores.max(axis=1,keepdims=True)
    u=match.utility(y,utility_scores)
    groups=x['groups']
    ng=groups.max()+1
    # Common random legal files and prompt partitions in exactly the original order.
    rng=np.random.default_rng(c.SEED+c.TASKS.index(task))
    f=c.DRAWS
    choices=design['starts']+rng.integers(design['n'],size=(f,n))
    draw=design['count'][choices,:m].astype(float).transpose(1,0,2).reshape(n,-1)
    test=np.vstack([(rng.permutation(ng)%c.FOLDS)[groups][None,:]==np.arange(c.FOLDS)[:,None]
        for _ in range(c.REPEATS)])
    tr=~test
    sel=c.leader((tr@draw).reshape(len(test),f,m))
    vals=[design['released'][:,:m]/5,design['mean'][:,:m]/5,match.auc(y,scores),u]
    decisions=np.stack([c.leader(tr@v) for v in vals],axis=1)
    weights=test.sum(axis=1)/(c.REPEATS*n)
    gaps=-np.diff(np.sort((tr@vals[1])/tr.sum(1)[:,None],axis=1)[:,::-1][:,:2],axis=1)[:,0]
    disagreement={}
    switch=np.zeros((m,m))
    grade=np.zeros((m,m))
    leave=np.zeros((f,2))
    freq=np.zeros(m)
    drawval=0.
    curve=[]
    for b,(mask,w,idx) in enumerate(zip(test,weights,sel)):
        count=np.bincount(idx,minlength=m)
        active=np.flatnonzero(count)
        d=np.zeros((m,m))
        for j,k in combinations(active,2):
            if (j,k) not in disagreement:
                disagreement[j,k]=c.different(top[:,:,j],top[:,:,k],y)
            d[j,k]=d[k,j]=disagreement[j,k][mask].mean()
            mass=2*w*float(count[j])*count[k]/(f*(f-1))
            switch[j,k]+=mass
            grade[j,k]+=mass*d[j,k]
        freq+=w*count/f
        drawval+=w*(count@u[mask].mean(0))/f
        # Removing file i deletes every ordered pair (i,l) and (l,i).
        # Reuse that same removed file for all folds, never jackknife folds.
        off=1-np.eye(m)
        for h,mat in enumerate((off,d)):
            per=mat@count
            total=per@count
            leave[:,h]+=w*(total-2*per[idx])/((f-1)*(f-2))
        curve.append((float(gaps[b]),float(count@off@count/(f*(f-1)))))
    actual=np.array([switch.sum(),grade.sum()])
    np.testing.assert_allclose(leave.mean(axis=0),actual,atol=1e-12)
    fixed=(np.take_along_axis(test@u,decisions,axis=1).sum(axis=0)/(n*c.REPEATS))
    if m==13:
        ref=json.loads((c.HERE/'crossfit.json').read_text())['results'][task]
        expect=[ref[k] for k in ['released','averaged','auc','direct','redraw','switch','different_grade']]
        np.testing.assert_allclose(np.r_[fixed,drawval,actual]*100,expect,atol=5.1e-7,rtol=0)
    full=np.array([v.mean(0) for v in vals])
    margins=full[1,int(full[1].argmax())]-full[1]
    field=dict(switch=actual[0],grade=actual[1],file_jackknife_se=jac(leave),frequencies=freq.tolist(),
        pairs=[dict(i=int(i),j=int(j),switch=switch[i,j],grade=grade[i,j]) for i,j in zip(*np.nonzero(switch))],
        fixed=dict(zip(['released','mean','auc','direct'],fixed.tolist())),random=drawval,
        mean_gap_quantiles=np.quantile(gaps,[0,.1,.5,.9,1]).tolist(),mean_gap_full=float(np.sort(margins)[1]),
        gap_curve=curve,full_scores=full.tolist())
    return field

def verify_rotations(words,cuts):
    """Check every entry's shift is a row-plus-column decomposition."""
    n,m=words.shape
    ranks=np.broadcast_to(np.arange(m),(n,m))
    a,b=(ranks[words==k].reshape(n,m//2) for k in (1,0))
    offsets=np.asarray(cuts)[:,None]
    raw=(a[:,:,None]<b[:,None,:]).astype(int)
    ax,bx=(a-offsets)%m,(b-offsets)%m
    alt=(ax[:,:,None]<bx[:,None,:]).astype(int)
    ia,ib=(a<offsets).astype(int),(b<offsets).astype(int)
    assert np.array_equal(alt-raw,ib[:,None,:]-ia[:,:,None])
    assert ia.sum()==ib.sum()
    return int(words[np.arange(n),cuts].sum())

def balanced(task,y,ranked,doc,mask,m=5):
    """One complete panel, no repeated text within row. Independent slot-priority tie-break."""
    rng=np.random.default_rng(42000+c.TASKS.index(task)+10*m)
    ids=[]; positions=[];seen=set()
    for i in range(len(y)):
        q,bodies=doc[i]
        key=' '.join(q.split())
        # Repeated prompts are kept only once here to avoid constraints across rows.
        if not mask[i] or key in seen: continue
        first={}
        for j in rng.permutation(len(bodies)):
            first.setdefault(' '.join(bodies[j].split()),j)
        take=[[j for j in first.values() if y[i,j]==g][:m] for g in (1,0)]
        if min(map(len,take))==m:
            ids.append(i);positions.append(rng.permutation(np.ravel(take)));seen.add(key)
    if not ids: return None
    a=np.asarray(ids)[:,None]
    yy=y[a,positions]
    ss=ranked[a,positions]
    assert np.isfinite(ss).all() and np.all(yy.sum(1)==m)
    order=np.argsort(-ss,axis=1,kind='stable')
    words=np.take_along_axis(yy[:,:,None],order,axis=1).transpose(2,0,1)
    out=[]
    for j,word in enumerate(words):
        bounds=rotation.bounds(word)
        for end in ('pooled_min','pooled_max'):
            cuts=rotation.witness(word,bounds[end])
            assert verify_rotations(word,cuts)==bounds[end]
        bounds['tied_rows']=int((np.diff(np.sort(ss[:,:,j],axis=1),axis=1)==0).any(axis=1).sum())
        out.append(bounds)
    lo=max(b['pooled_min'] for b in out)
    hi=min(b['pooled_max'] for b in out)
    return dict(rows=len(ids),judges=out,common=[lo,hi],all_orders_sufficient=(hi-lo+1>=len(out)))

def run():
    extra=leader_transfer.scores()
    result={}
    store=c.DATA
    ppe.ensure(store)
    for task in c.TASKS:
        x,meta=ppe.load(store,task)
        scores=np.concatenate((x['scores'][:,:,:13],extra[task]),axis=2)
        assert scores.shape==(len(x['y']),32,16)
        raw,_=curves.inputs(store,task,check_release=False)
        targets=np.concatenate((raw['scores'].transpose(1,2,0),extra[task]),axis=2)
        assert np.array_equal(raw['label'],x['y'])
        assert np.array_equal(targets[:,:,13:],scores[:,:,13:])
        des=match.support(x['y'],x['original'])
        paired=match.alternatives(scores,x['length'],des)
        with zipfile.ZipFile(store/'data.zip') as z:
            original=json.loads(z.read(f'data/{task}_best_of_k/{ppe.FIRST}.json'))
            doc=ppe.standardize(original,sorted(map(ppe.tag,original)))[3]
            error=next(name for name,file in meta['files'].items() if file['errors']) if any(v['errors'] for v in meta['files'].values()) else None
            valid=np.ones(len(targets),dtype=bool)
            if error:
                assert sum(f['errors']>0 for f in meta['files'].values())==1
                rows=json.loads(z.read(f'data/{task}_best_of_k/{error}.json'))
                bad=ppe.standardize(rows,sorted(map(ppe.tag,original)))[4]
                valid=~bad.any(1)
            # 'curves' returns ordinal ranks with error scores set to -inf before ranking.
            for j in range(13):
                assert np.array_equal(curves.ranks(scores[valid,:,j]),raw['native'][j,valid])
        ans=dict(models=meta['models'][:13]+extra['names'],rows=len(x['y']),prompts=meta['prompts'],
                 released_calls_per_model=int(sum(len(set(v.ravel())) for v in x['original'])))
        for m in [13,16]:
            field=cross(task,x,scores[:,:,:m],targets[:,:,:m],paired)
            ans[str(m)]=field
            print(task,m,'switch',field['switch'],'grade',field['grade'],'mc_se',field['file_jackknife_se'],
                'fixed',field['fixed'],'random',field['random'])
        ans['balanced']={str(k):balanced(task,x['y'],targets,doc,valid,k) for k in [2,3,5,8]}
        print(task,'common intervals',[(k,a['rows'],a['common']) for k,a in ans['balanced'].items() if a])
        result[task]=ans
    path=Path(os.environ['RANK_PRIVATE'])/'ppe_dev.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': run()
