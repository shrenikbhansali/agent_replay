"""No grader calls. After all fits close, unmask failed marks for prediction and decide deployment."""
from rank448 import *
from rank433 import segments,Fraction,maximum,cutoff
from service443 import rollout
from pending431 import summary
from querystats import csvfile
from collections import Counter
LOCK=OUT/'deployment.json'
ALPHA=Fraction(1,20)
def seals():
    jobs={}
    for s,k in itertools.product(SIZES,SEEDS):
        p=ordered(s,k);r=read(p)
        assert set(r['agents'])==set(CELLS)and r['inputs']==hash2(s,k)
        assert r['inputs']['models']=={v:sha(location(opts(s,v,k)))for v in ARMS}
        assert all(g['order']==fixed(g['margin'])for g in r['agents'].values())
        jobs[p.name]=sha(p)
    return dict(ranks=jobs,code={t:sha(ROOT/'src'/f'{t}.py')for t in ('decide448','service443','pending431',
           'rank433','teacher448','trial448','rank448','replay448')},protocol=sha(ROOT/'notes'/'448_inside_pre.md'))
def exposure(s,k):
    # Caller verifies the freeze first. Read randomized marks only, never a grader table.
    p=ROOT/'.bench'/'inside448'/f'marks{k}.json'
    z=read(p)
    assert z['k']==k and z['code']==sha(ROOT/'src'/'teacher448.py')
    return z['J'],sha(p)
def transfers(t,n,method):
    if method=='positive':return [u for u,z in t['tests'].items()if z>0]
    if method=='pilot':return []
    if method=='always':return list(t['tests'])
    if n==0:return []
    if n==len(t['order']):return list(t['tests'])
    q=t['order'][n-1];cut=(-t['margin'][q],tie(q))
    assert [u for u in t['order']if (-t['margin'][u],tie(u))<=cut]==t['order'][:n]
    return [u for u,w in t['tests'].items()if (-w,tie(u))<=cut]
def predict(t,J,free):
    U=t['order'];d=len(U)
    assert U==fixed(t['margin'])
    labels=np.array([J[u]for u in U],int)
    assert np.isin(labels,[0,1,2]).all()
    polls=(labels==0).astype(int)-(labels==1).astype(int)
    prefix=np.r_[0,np.cumsum(polls)]
    vals=np.array([t['margin'][u]for u in U],float)
    npos=int((vals>0).sum())
    assert (vals[:npos]>0).all()and (vals[npos:]<=0).all()
    nF=int(sum(labels==0));nB=int(sum(labels==1));K=d-nF-nB
    base=t['b']+nF-K
    records={}
    def item(key,n,plan,lower,p,affirm,net_alpha=ALPHA,mode=''):
        x=int(prefix[n]);tr=transfers(t,n,mode or key)
        C=rollout(d,net_alpha)
        records[key]=dict(count=n,plan=plan,votes=x,peak=int(prefix[plan]),approve=int(affirm),p=p,
               bound=lower,change=int(sum(labels[:n]==2)),pilot=base,free=free,K=K,D=d,afail=nF,bfail=nB,
               aok=t['a'],bok=t['b'],net=base+free+x,charge=C,netlow=base+free+x-C,dev=tr)
    item('pilot',0,0,0,1.,False)
    for name,n in [('positive',npos),('always',d)]:
        z=summary(n,int(prefix[n]),int(sum(labels[:n]==2)))
        item(name,n,n,z['guarantee'],z['p'],n>0)
        if name=='always':
            item('test',n*z['approve'],n,max(0,z['guarantee']),z['p'],z['approve'],mode='always'if z['approve']else'pilot')
    for method,alpha in [('flat',ALPHA),('flat3',ALPHA/3),('line',ALPHA)]:
        if not d:
            if method!='flat3':item(method+'_raw',0,0,0,1.,False)
            item(method,0,0,0,1.,False,alpha)
            continue
        use,ask,Q,r=segments(vals,polls,np.zeros(d,int),method.rstrip('3'),alpha)
        m=r['n'];n=m*r['affirm']
        assert np.array_equal(ask,np.arange(d)<m)and np.array_equal(use,np.arange(d)<n)
        assert prefix[m]==r['raw']
        if method.startswith('flat'):assert m==int(prefix.argmax())
        if method!='flat3':item(method+'_raw',m,m,r['lower'],r['p'],m>0)
        item(method,n,m,max(0,r['lower']),r['p'],r['affirm'],alpha)
    return records
def decisions(s,k):
    b=load(s,k);t=read(ordered(s,k))['agents'];z=read2(s,k,b)
    J,digest=exposure(s,k)
    assert list(J)==b.U and all(J[u]==0 for u in b.A)
    out={}
    for v in ARMS:
        r=verified(opts(s,v,k),b)
        for c,h in itertools.product('MH','SV'):
            key=v+c+h
            g=t[key];types,ans=choose(b,r,c,h)
            B=set(z[key]);A=set(b.A)
            assert all((J[u]==1 or types[u]=='free')and ans[u]is not None for u in B)
            bad={u for u in b.U if types[u]=='disagree'}
            assert set(g['order'])==(bad-A-B)
            assert g['a']==len(bad&A)and g['b']==len(bad&B)
            assert set(g['tests'])=={u for u in b.T if types[u]=='disagree'}
            free=sum(1 for u in B if types[u]=='free')
            out[key]=predict(g,J,free)
        del r
    return dict(runs=out,coins=digest)
def code(s,k):return s+'_'+str(k)
def run():
    assert not LOCK.exists()
    L=seals()
    choices={};rows=[]
    for s,k in itertools.product(SIZES,SEEDS):
        choices[code(s,k)]=q=decisions(s,k)
        for learner,p in q['runs'].items():
            for key,datum in p.items():
                rows.append(dict(s=s,seed=k,cell=learner,rule=key,dev_ct=len(datum['dev']),
                  **{z:y for z,y in datum.items()if z!='dev'}))
                if learner==PRIMARY and key=='flat':
                    print('predict',s,k,learner,{z:y for z,y in datum.items()if z!='dev'},flush=True)
    csvfile(OUT/'predictions.csv',rows)
    assert L==seals()
    print('decided',write(LOCK,dict(sources=L,policies=choices,csv=sha(OUT/'predictions.csv'))))
if __name__=='__main__':run()
