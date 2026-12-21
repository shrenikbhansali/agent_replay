"""Choose cutoffs after every ordering is registered. Only the pilot ledger is opened."""
from trial437 import (ROOT,BASE,SEED,read,write,sha,np,ghash,requests,positive,SCORES,SELECTED,LABEL,
                      POST,REPS,REFS,freeze,os,release)
from rank433 import segments,cutoff,maximum,penalty
from fractions import Fraction
from pending431 import threshold,bound
def key(ids,m,i):return (-float(m['score'][i]),ghash('437|tie|'+ids[i]))
def check(ids,m,trial,wins):
    n=len(trial);order=lambda i:key(ids,m,i)
    assert m['ref']in REFS and len(m['alt'])==len(m['score'])==len(m['alias'])==len(ids)
    assert all(a in range(3)and a!=m['ref']for a in m['alt'])
    assert m['trial']==sorted((i for i in range(n)if ids[i]not in wins and not m['alias'][i]),key=order)
    assert m['dev']==sorted((i for i in range(n,len(ids))if not m['alias'][i]),key=order)
def inputs():
    # The pilot file contains the attempted agent or the pending mark. No outcomes on pending tasks.
    from execute437 import STAMP,KEY,sealed
    q=requests();ids=q['trial']+q['dev']
    t=read(SCORES)
    assert t['freeze']==freeze()and t['ids']==ids and len(t['ranking'])==len(REPS)
    for r,z in enumerate(t['ranking']):
        w=release(r)
        assert r==z['r']and z['frozen']==sha(positive(r)) and set(w)<=set(q['trial'])
        assert [m['ref']for m in z['choices']]==list(REFS)
        for m in z['choices']:check(ids,m,q['trial'],w)
    sealed()
    k=read(KEY)
    assert k['ids']==q['trial']
    return q,t,k['assignment'],sha(STAMP)
def votes(m,A):
    I=np.asarray(m['trial'],int);a=np.array(m['alt'])[I]
    marks=np.asarray(A,int)[I]
    assert np.isin(marks,[0,1,2,3]).all()
    return (marks==m['ref']).astype(int)-(marks==a).astype(int),marks==POST
def schedule(ids,m,A):
    marks,pending=votes(m,A)
    order=m['trial']
    dev=m['dev']
    rank=np.array([m['score'][i]for i in order])
    d=len(order);assert (np.diff(rank)<=0).all()
    records=[]
    for method,k in [('never',0),('positive',int((rank>0).sum())),('all',d)]:
        s=int(marks[:k].sum());p=bound(k,s)
        records.append(dict(method=method,k=k,dev_k=sum(m['score'][i]>0 for i in dev)if method=='positive'else
                       len(dev)if method=='all'else 0,n=k,votes=s,proposed=int(sum(pending[:k])),
                       cost=0,intercept=threshold(k),lower=s-threshold(k)+1,p=float(p),
                       affirm=int(p<=Fraction(1,20)),family=int(p<=Fraction(1,240))))
    for kind in ('line','flat'):
        a,c,panels,decision=segments(rank,marks,np.zeros(d,int),kind)
        k=int(c.sum())
        assert np.array_equal(c,np.arange(d)<k)and np.array_equal(a,c&bool(decision['affirm']))
        # Derive the cutoff on future scores from the last accepted item.
        dk=0 if k==0 else len(dev)if k==d else sum(key(ids,m,i)<=key(ids,m,order[k-1])for i in dev)
        spec=panels[0];assert spec['k']==k and spec['score']==decision['raw']
        b=cutoff(maximum(d,spec['L']),Fraction(1,240))
        best=decision['raw']-decision['penalty']
        records.append(dict(method=kind,k=k,dev_k=dk,n=d,votes=decision['raw'],
                     proposed=int(sum(pending[:k])),cost=decision['penalty'],intercept=decision['cut'],
                     lower=decision['lower'],p=decision['p'],affirm=decision['affirm'],family=int(best>=b)))
    return records
def decisions(q,t,assignment):
    out=[]
    for r,z in enumerate(t['ranking']):
        a=assignment[r]
        for m in z['choices']:
            records=schedule(t['ids'],m,a)
            out.append(dict(r=r,ref=m['ref'],records=records))
    return out
def marks():return {p:sha(ROOT/'src'/(p+'.py'))for p in ('choose437','rank433','pending431','reject422')}
def run():
    q,t,A,ledger=inputs()
    out=decisions(q,t,A)
    result=write(SELECTED,dict(inputs=ledger,order=sha(SCORES),code=marks(),records=out))
    for x in out:
        z=next(v for v in x['records']if v['method']=='line')
        print('decision',x['r'],LABEL[x['ref']],z['k'],z['votes'],z['lower'],z['affirm'],z['family'])
    print('frozen',result,flush=True)
if __name__=='__main__':
    os.umask(0o077);run()
