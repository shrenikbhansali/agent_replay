"""Grade the estimates and the policy decisions only after all learning and audits are locked.
Training-stream quantities describe these histories. Transfer scores use disjoint dev tool sets."""
from credit428 import ROOT,HERE,FINAL,REPS,RATES,ARMS,MASKS,INTERACT,MAIN,SETTINGS,SYSTEMS,np
from credit428 import get,read,write,sha,feedback,codes,hashes,allchecks,receipts,compute,csvfile
from structlaw import truth,AREACODES,boards
from graph_engine import references
from querystats import dump
from collections import defaultdict
from pathlib import Path
import csv,itertools,sys,os,json,math
OUT=FINAL/'scores'
def replay():
    doc=read(FINAL/'evidence.json')
    assert doc['cells']==allchecks() and doc['receipts']==receipts()and doc['src']==hashes()
    post=compute()
    for rows,tag,name in zip(post,('tests','interactions'),('evidence','effects')):
        p=FINAL/(name+'.csv')
        assert doc[tag]==sha(p)
        with p.open()as f:assert list(csv.DictReader(f))==[{k:str(v)for k,v in x.items()}for x in rows]
    A,F=post
    assert len(A)==144*len(SYSTEMS)and len(F)==48*len(INTERACT)
    return {(x['m'],x['a'],x['r'],x['q'],x['arm']):x for x in A},{(x['m'],x['a'],x['r'],x['contrast']):x for x in F}
def structure(z,ids,split):
    plans=lambda k:{u:z['menu'][u][k]for u in ids}
    y=np.stack([truth(z,plans(k),split)for k in ('A','B')],axis=1).astype(int)
    assert (y.sum(1)<=1).all()
    area=AREACODES[z['a']];ref=references(area,split,boards(area,split))
    assert list(ref)==ids
    g=[str(r['group'])for r in ref.values()]
    check=lambda p:np.array([int(tuple((i,i)for i in p[u][0])==r['nodes'] and
                         tuple(map(tuple,p[u][1]))==r['links'])for u,r in ref.items()])
    assert all(np.array_equal(check(plans(k)),y[:,j])for j,k in enumerate('AB'))
    return y,np.array(g),check
def validate(x,idx):
    return int(x[idx].sum())
def one(key,z,Y,T,freecheck,A,E):
    m,a,r,q=key;I=z['train'];n=len(I);nt=len(T)
    p,free=codes(*key)
    J,H=feedback(*key,z);F=~H
    assert np.array_equal(H,Y[np.arange(n),J])
    y=Y[:,1]-Y[:,0];t=T[:,1]-T[:,0]
    refs=T[:,0];solved=T.sum(1)
    results=[];effects=[];scores={'base':refs,'possible':solved,'alternative':T[:,1]}
    changes={}
    for name in SYSTEMS:
        row=A[m,a,r,q,name]
        b=p[name][:n];c=p[name][n:]
        delta=b*y;test=c*t
        known=validate(delta,H);actual=validate(delta,F);gain=int(test.sum())
        changes[name]=delta,test
        pos=(b==1)&F
        no=pos&(y==0)
        assert int(pos.sum())==row['d'] and known==row['known']
        plus=(1-2*J)
        assert (plus[pos&~no]==y[pos&~no]).all()
        noise=validate(plus,no)
        assert row['sign']==actual+noise
        ok=row['gate'];bad=row['badgate'];train=row['trainGate']
        adj=int(row['pp']<=.05/(len(SYSTEMS)-1))
        flipped=int((test>0).sum());dropped=int((test<0).sum())
        assert gain==flipped-dropped
        results.append(dict(**row,base=int(Y[:,0].sum()),possible=int(Y.sum()),other=int(Y[:,1].sum()),
            residual=actual,overall=actual+known,wins=int((delta[F]>0).sum()),losses=int((delta[F]<0).sum()),
            silent=int(no.sum()),error=noise,covered=int(row['lower']<=actual<=row['upper'])if q==50 else '',
            null=int(actual<=0),fp=ok*int(actual<=0),fpbad=bad*int(actual<=0),
            devN=nt,devA=int(refs.sum()),devPossible=int(solved.sum()),devSwap=int(c.sum()),
            up=flipped,down=dropped,gain=gain,future=int(gain>0)-int(gain<0),
            after=ok*gain,train_after=train*gain,bad_after=bad*gain,adjusted=adj,adj_after=adj*gain))
        scores[name]=refs+test
        scores[name+'-A']=test
        if name==MAIN:
            for k,g in [('screen',ok),('train',train),('naive',bad)]:
                scores[k+'-A']=g*test
                scores[k+'-always']=(g-1)*test
    for arm in ARMS:
        assert list(free[arm])==z['dev']
        u=freecheck(free[arm])
        if r==0:assert np.array_equal(truth(z,free[arm],'dev'),u)
        scores['open_'+arm]=u
        scores['open_'+arm+'-A']=u-refs
        scores['open_'+arm+'-menu']=u-scores[MAIN if arm=='hit'else arm]
    for arm in ARMS[1:]:
        scores['open_hit-'+arm]=scores['open_hit']-scores['open_'+arm]
    for name in SYSTEMS:scores['joint-'+name]=scores[MAIN]-scores[name]
    for contrast,coef in INTERACT.items():
        delta=sum(v*changes[k][0]for k,v in coef.items());test=sum(v*changes[k][1]for k,v in coef.items())
        scores[contrast]=test
        if q==50:
            row=E[m,a,r,contrast]
            actual=validate(delta,F)
            assert row['known']==validate(delta,H)
            val=sum(v*p[k][:n]for k,v in coef.items())
            silent=val[F&(y==0)]
            assert row['variance_bound']==int(val[F]@val[F])
            effects.append(dict(**row,truth=actual,alltruth=int(delta.sum()),
                  error=row['residual']-actual,variance=int(silent@silent),
                  cover=int(abs(row['residual']-actual)<=row['halfwidth']),future=int(test.sum()),nt=nt))
    return results,effects,scores
def average(rows):
    g=defaultdict(list);keys=('m','a','q','arm')
    for d in rows:g[tuple(d[t]for t in keys)].append(d)
    out=[]
    for k,L in g.items():
        assert len(L)==len(REPS)and set(x['r']for x in L)==set(REPS)
        mean=lambda t:float(np.mean([r[t]for r in L]))if L[0][t]!=''else ''
        const={t:v for t,v in zip(keys,k)}
        d=dict(**const,**{t:mean(t)for t in L[0]if t not in keys and t!='r'})
        d.update(decisions=sum(x['gate']for x in L),help=sum(x['after']>0 for x in L),harm=sum(x['after']<0 for x in L),
             tie=sum(x['after']==0 for x in L),rms=float(np.mean([x['error']**2 for x in L])**.5))
        out.append(d)
    return out
def run():
    A,E=replay()
    print('all tests and decisions reproduced',len(A),len(E),flush=True)
    OUT.mkdir(exist_ok=True)
    rows=[];effects=[]
    for m,a in SETTINGS:
        z=get(m,a)
        Y,U,_=structure(z,z['train'],'stream');T,G,freecheck=structure(z,z['dev'],'dev')
        assert set(U).isdisjoint(G)
        stack={}
        for q in RATES:
            X=[]
            for r in REPS:
                d,e,v=one((m,a,r,q),z,Y,T,freecheck,A,E)
                rows+=d;effects+=e;X.append(v)
            stack[q]={k:np.mean([x[k]for x in X],axis=0)for k in X[0]}
            np.savez_compressed(OUT/f'percase_{m}_{a}_{q}.npz',ids=z['dev'],groups=G,
                **{k:np.stack([x[k]for x in X])for k in X[0]})
            scores=dump(OUT,f'paired_{m}_{a}_{q}',G,np.ones(len(T),bool),stack[q])
            print('transfer',m,a,q,len(T),len(set(G)),{k:round(scores[k]['mean']*100,3)for k in
               ('base',MAIN,MAIN+'-A','screen-A','train-A','open_hit','possible')},flush=True)
        contrasts={}
        for high,lo in ((80,50),(95,50),(95,80)):
            for tag in (MAIN,'open_hit','screen-A','naive-A','train-A','model','rules','noread'):
                contrasts[f'{tag}_{high}-{lo}']=stack[high][tag]-stack[lo][tag]
        dump(OUT,f'byrate_{m}_{a}',G,np.ones(len(T),bool),contrasts)
    assert len(rows)==len(A)and len(effects)==len(E)
    csvfile(OUT/'runs.csv',rows);csvfile(OUT/'interactions.csv',effects)
    csvfile(OUT/'means.csv',average(rows))
    print('done',len(rows),len(effects),write(OUT/'verified.json',
        dict(source=sha(ROOT/'src'/'grade428.py'),input=sha(FINAL/'evidence.json'),outputs={
         p.name:sha(p)for p in sorted(OUT.iterdir())if p.suffix in ('.csv','.npz')})),flush=True)
if __name__=='__main__':run()

