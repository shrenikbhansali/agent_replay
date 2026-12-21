"""Open failed identities only once all policies have been frozen. No oracle utility on untried plans."""
from rule423 import ROOT,OUT,read,write,sha,record,decisions,load,PRIMARY,np
from pair423 import panel,SEEDS
from reject422 import summary
from querystats import csvfile
from pathlib import Path
import sys,os,json
VAULT=ROOT/'.bench'/'pair423'
DIR=OUT/'audits'
SIZES=('7','1')
def marks():return {f:sha(ROOT/'src'/f)for f in ('credit423.py','reject422.py','rule423.py','log423.py','querystats.py')}
def locked():
    for seed in SEEDS:
        b=load(seed)
        for s in SIZES:
            r=decisions(s,seed,b)
            assert r['ids']==[u for u in b.ids if len(b.ms[u]['pair'])==2]
            assert r['train']==[u for u in r['ids']if u in b.A]
            assert set(r['deploy'])==set(r['cv'])
            assert all(len(v)==len(r['ids'])and set(v)<={0,1}for v in r['deploy'].values())
            assert all(len(v)==len(r['train'])and set(v)<={0,1}for v in r['cv'].values())
    return {f'{s}_{k}':sha(record(s,k))for s in SIZES for k in SEEDS}
def log(b,seed):
    f=VAULT/str(seed)
    rec=read(f/'receipt.json')
    assert rec['code']==sha(ROOT/'src'/'log423.py')and rec['release']==b.release and rec['run']==seed
    assert rec['tape']==sha(f/'tape.json')and rec['service']==sha(f/'service.json')
    tape=read(f/'tape.json');L=read(f/'service.json')
    assert set(tape)=={u for u in b.U if len(b.ms[u]['pair'])==2}and set(tape.values())<={0,1}
    assert [u for u,j,y in L]==[u for u in b.U if b.ms[u]['pair']]
    assert all(j==b.ms[u]['pair'][tape.get(u,0)]and y in (0,1)for u,j,y in L)
    assert {u:j for u,j,y in L if y}==b.A
    return tape,L
def group(b,s,k):
    z=decisions(s,k,b)
    I=z['ids'];P=z['train'];T=set(b.T)
    hit=np.array([u in b.A for u in I])
    dev=np.array([u in T for u in I])
    fail=~hit&~dev
    assert not (dev&hit).any()
    actual=np.array([b.ms[u]['pair'].index(b.A[u])for u in P])
    return z,I,hit,dev,fail,actual
def pairs(z):
    for arm in z['deploy']:
        yield arm,'plurality'
        if arm not in ('plurality','structure'):yield arm,'structure'
    for g in ('D_D','D_M','D_DX','M_DM','only_D','B_DM','all','chooseTrain','chooseCV'):
        yield PRIMARY,g
    for g in ('D','M','DM','X'):yield 'M_'+g,'D_'+g
def credit(b,s,k,tape):
    z,I,hit,dev,fail,y=group(b,s,k)
    raw={arm:np.asarray(v)for arm,v in z['deploy'].items()}
    cv={arm:np.asarray(v)for arm,v in z['cv'].items()}
    J=np.array([tape[u]for u,test in zip(I,fail)if test])
    out=[]
    for a,c in pairs(z):
        A=raw[a];C=raw[c]
        diff=(A!=C)
        known=int((A[hit]==y).sum()-(C[hit]==y).sum())
        validate=int((cv[a]==y).sum()-(cv[c]==y).sum())
        d=int(diff[fail].sum())
        score=int((C[fail]==J).sum()-(A[fail]==J).sum())
        stat=summary(d,score,known)
        out.append(dict(size=s,seed=k,arm=a,comparator=c,n=len(b.U),allfail=len(b.U)-len(b.A),pairs=int((~dev).sum()),
             positive=int(hit.sum()),negative=int(fail.sum()),validation=validate,**stat))
        if a==PRIMARY and c=='plurality':
            print('audit',s,k,'known',known,'out of fold',validate,'d',d,'estimate',score,stat['l'],stat['r'],stat['p'],flush=True)
    return out
def main():
    pins=locked()
    assert panel()==read(OUT/'menus.json')
    rows=[];seal={}
    for k in SEEDS:
        b=load(k);tape,L=log(b,k)
        seal[str(k)]=sha(VAULT/str(k)/'receipt.json')
        for s in SIZES:rows.extend(credit(b,s,k,tape))
    DIR.mkdir(exist_ok=True)
    f=DIR/'estimates.csv';assert not f.exists()
    csvfile(f,rows)
    print('all estimates',len(rows),write(DIR/'estimates.json',dict(posts=pins,marks=marks(),receipts=seal,hash=sha(f))))
if __name__=='__main__':main()

