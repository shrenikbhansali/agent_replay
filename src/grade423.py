"""Private audit of the one-bit estimates and separate development assessment.
Requires all six frozen policy sets and all estimates before reference access."""
from credit423 import ROOT,OUT,DIR,VAULT,SIZES,SEEDS,PRIMARY,load,locked,log,group,pairs,credit,marks,sha,read,write,csvfile,np
from querystats import dump
from queryoracle import lookup,checks
from log423 import price
from reject422 import summary
from pathlib import Path
import csv,os,sys,collections
def inputcheck():
    a=read(DIR/'estimates.json')
    assert a['posts']==locked()and a['marks']==marks()and a['hash']==sha(DIR/'estimates.csv')
    z=[]
    for seed in SEEDS:
        assert a['receipts'][str(seed)]==sha(VAULT/str(seed)/'receipt.json')
        b=load(seed);t,_=log(b,seed)
        for s in SIZES:z.extend(credit(b,s,seed,t))
    with (DIR/'estimates.csv').open()as f:
        rows=list(csv.DictReader(f))
    assert [{k:str(v)for k,v in d.items()}for d in z]==rows
    return {(r['size'],r['seed'],r['arm'],r['comparator']):r for r in z}
def verify(b,k,t,x):
    tape,L=log(b,k)
    assert read(VAULT/str(k)/'receipt.json')['files']==checks('7',6)
    for u,j,y in L:assert price(u,j,t,x)==y
    Y={}
    for u in b.ids:
        m=b.ms[u];pair=m['pair']
        r=[price(u,j,t,x)for j in pair]
        assert sum(r)<=1
        Y[u]=r
    assert {u:b.ms[u]['pair'][tape.get(u,0)]for u in b.U if Y[u]and Y[u][tape.get(u,0)]}==b.A
    return Y,tape
def array(v):return np.asarray(v,int)
def evaluate(s,k,b,T,Y,tape):
    z,I,hit,dev,fail,_=group(b,s,k)
    A={name:array(v)for name,v in z['deploy'].items()}
    V=array([Y[u]for u in I])
    check={u:i for i,u in enumerate(I)}
    def metric(raw,ids):
        return array([Y[u][raw[check[u]]]if u in check else sum(Y[u])for u in ids])
    def baseline(ids):return array([Y[u][0]if Y[u]else 0 for u in ids])
    scores={name:V[np.arange(len(I)),v]for name,v in A.items()}
    test={name:metric(v,b.T)for name,v in A.items()}
    B=baseline(b.U);H=baseline(b.T)
    assert np.array_equal(H,test['plurality'])
    potential=array([sum(Y[u])for u in b.T])
    controls={'reachable':potential,'voted':H}
    private=[]
    for a,c in pairs(z):
        v=T[s,k,a,c]
        w=scores[a]-scores[c]
        diff=A[a]!=A[c]
        true=int(w[fail].sum());pos=int(w[hit].sum())
        assert pos==v['known']
        assert int(diff[fail].sum())==v['disagree']and int(w[~dev].sum())==true+pos
        d=diff&fail;n=int(d.sum())
        cover=int(np.count_nonzero(w[d]));noise=n-cover
        tie=v['residual']-true
        assert abs(tie)<=noise and (noise-tie)%2==0
        change=test[a]-test[c]
        assert int(w[dev].sum())==int(change.sum())
        assert np.array_equal(metric(A[a],b.U)-metric(A[c],b.U),
            array([w[check[u]]if u in check else 0 for u in b.U]))
        private.append(dict(**v,actual=true,solved=cover,unsolved=noise,improved=(cover+true)//2,
          regressed=(cover-true)//2,actualall=true+pos,contained=int(v['l']<=true<=v['r']),
          loggain=100*(true+pos)/len(b.U),estimatepp=100*v['estimate']/len(b.U),
          residualpp=100*true/len(b.U),positivesonly=200*pos/len(b.U),crossfit=200*v['validation']/len(b.U),
          failureonly=200*v['residual']/len(b.U),rmspp=100*np.sqrt(noise)/len(b.U),
          approvals=len(b.A),vote_stream=int(B.sum()),reachable_stream=sum(sum(Y[u])for u in b.U),
          devsize=len(H),devgain=100*float(change.mean()),devscore=100*float(test[a].mean()),
          devbetter=int((change>0).sum()),devworse=int((change<0).sum())))
        controls[a+'-'+c]=change
    assert len({(r['arm'],r['comparator'])for r in private})==len(private)
    for a,r in test.items():controls[a]=r
    return private,controls
def main():
    T=inputcheck()
    t,x=lookup('7',6)
    rows=[];features={}
    for k in SEEDS:
        b=load(k);Y,tape=verify(b,k,t,x)
        for s in SIZES:
            priv,X=evaluate(s,k,b,T,Y,tape)
            rows.extend(priv)
            for i,z in X.items():features.setdefault(s+'_'+i,[]).append(z)
    assert len(rows)==len(T)
    assert all(len(x)==len(SEEDS)for x in features.values())
    db=np.array([b.W[u]['db']for u in b.T])
    assert len(set(db))==28 and set(db).isdisjoint({b.W[u]['db']for u in b.U})
    avg={name:np.mean(np.stack(v),axis=0)for name,v in features.items()}
    for name in ('plurality','structure','memorize','reachable','first'):
        assert np.array_equal(avg['1_'+name],avg['7_'+name])
    assert np.array_equal(avg['7_memorize'],avg['7_plurality'])
    for key in ('structure',PRIMARY,'all'):
        avg['size_'+key]=avg['7_'+key]-avg['1_'+key]
    out=DIR/'actual.csv';assert not out.exists()
    csvfile(out,rows)
    test=dump(DIR,'development',db,np.ones(len(db),bool),avg)
    names=['plurality','structure',PRIMARY,'B_DM','M_DM','only_D','all','chooseCV','chooseTrain','reachable']
    for s in SIZES:
        for key in names+[PRIMARY+'-plurality',PRIMARY+'-structure',PRIMARY+'-B_DM']:
            mu=test[s+'_'+key]
            print('dev',s,key,*(round(100*mu[v],3)for v in ('mean','low','high')),flush=True)
    for r in rows:
        if r['arm']==PRIMARY and r['comparator']=='plurality':
            print('primary',*[r[v]for v in ('size','seed','approvals','vote_stream','disagree','known','validation',
                'residual','l','r','actual','solved','p','devgain')],flush=True)
    sig={p.name:sha(p)for p in [out,DIR/'development.csv',DIR/'estimates.json',ROOT/'src'/'grade423.py',ROOT/'src'/'queryoracle.py']}
    print('private',write(DIR/'complete.json',dict(files=sig,oracle=checks('7',6),models=locked())))
if __name__=='__main__':main()

