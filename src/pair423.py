"""Public menus and positive records. The failed action index is absent by design."""
import agent_signals
from drafts import ROOT,HOME,public,hashed,sha,read,write
from refresh import retrieve,multiple,normalize
from pathlib import Path
from types import SimpleNamespace as NS
import collections,sys,numpy as np
OUT=HOME/'pair423'
SEEDS=(4231,4232,4233)
ORDER=(1,0,2,3,4,5)
def basefiles():
    return [ROOT/'notes'/f for f in ('349_execute_pre.md','352_review_pre.md','423_referee_pre.md')]+[
        ROOT/'src'/f for f in ('pair423.py','refresh.py','drafts.py','reviewcheck.py','reviewdata.py','agent_signals.py')]
def mark():
    return {p.name:sha(p)for p in basefiles()+[HOME/'manifest.json',HOME/'prompts.json']}
def make(eq):
    a,b=eq;items=[]
    assert len(a)==len(b)==6
    valid=[i for i in ORDER if a[i]>=0]
    assert set(valid)=={i for i in ORDER if b[i]>=0}
    for j in sorted(valid,key=lambda j:-a.count(a[j])):
        if b[j] not in {b[i]for i in items}:items.append(j)
    assert len(items)==len(set(b)-{-1})
    return items[:2]
def panel():
    from reviewcheck import data
    v,x,o=data('7')
    U=v['stream']+v['dev']
    assert len(set(U))==6991 and set(U)==set(o)
    menus={}
    for u in U:
        y=o[u];eq=y['group'];pair=make(eq)
        assert all(y['meta'][i][0]=='ok' for i in pair)
        docs=[x[key]for key in v['work'][u]['actions']]
        docs=[{k:d[k]for k in ('sql','how','inp','out','eos')}for d in docs]
        assert len(docs)==6
        assert all(docs[i]['sql']for i in pair)
        menus[u]=dict(pair=pair,eq=eq,meta=y['meta'],docs=docs)
    return dict(mark=mark(),task={u:dict(db=v['work'][u]['db'],q=v['work'][u]['q'],
        prompt=v['work'][u]['actions'][1])for u in U},menus=menus,stream=v['stream'],dev=v['dev'])
def inputs(seed):
    assert int(seed)in SEEDS
    return OUT/'menus.json',OUT/f'approved{seed}.json'
def load(seed):
    pp,hh=inputs(seed)
    v=read(pp);h=read(hh)
    assert v['mark']==mark() and h['menus']==sha(pp)and h['study']==423 and h['run']==int(seed)
    assert set(h)=={'menus','study','run','wins'}
    U=v['stream'];T=v['dev'];ms=v['menus'];A=h['wins']
    assert len(U)==5747 and len(T)==1244 and len(set(U+T))==len(U+T)
    assert set(A)<=set(U)and all(A[u]in ms[u]['pair'] for u in A)
    return NS(ids=U+T,U=U,T=T,A=A,ms=ms,W=v['task'],pub=sha(pp),release=sha(hh))
def fold(b,u):
    return int(hashed('423|'+b.W[u]['db']),16)%2
def winner(b,u):
    return b.ms[u]['docs'][b.A[u]]['sql']
def pairs(b):
    return [u for u in b.ids if len(b.ms[u]['pair'])==2]
def fixed(b,tag):
    assert tag in ('full','f0','f1')
    select=(lambda u:True)if tag=='full'else (lambda u:fold(b,u)==int(tag[1]))
    bank=[u for u in b.U if u in b.A and select(u)]
    # Full scores supply deployment and diagnostic in-sample estimates.
    # Training half t supplies scores only for the other half's positive pairs.
    score=[u for u in pairs(b)if tag=='full'or (u in b.A and not select(u))]
    assert len(bank)>500 and score
    return bank,score
def contexts(b,tag):
    A,V=fixed(b,tag)
    W=list(dict.fromkeys(A+V))
    M,X=retrieve({'work':b.W},A,W)
    prompts=read(HOME/'prompts.json')
    bank=set(A);doc={u:(b.W[u]['q'],winner(b,u))for u in A}
    for I in M,X:
        for u in W:
            assert set(I[u])<=bank and len({b.W[x]['db']for x in I[u]+[u]})==4
            assert all(normalize(b.W[u]['q'])!=normalize(b.W[x]['q'])for x in I[u])
    def text(u,key):
        q=prompts[b.W[u]['prompt']]
        if key=='D':return q
        assert key in ('M','X')
        return multiple([doc[x]for x in (M if key=='M'else X)[u]],q)
    return NS(A=A,V=V,text=text,demos=dict(M=M,X=X))
def study(s,arm,seed):
    assert s in ('1','7')and arm in ('D','M','B')and int(seed)in SEEDS
    return NS(study=423,generator='7',s=s,arm=arm,seed=int(seed),epochs=2,batch=16,peak=1.e-4,rank=8)
if __name__=='__main__':
    p=panel();path=OUT/'menus.json'
    assert not path.exists()
    print('public',write(path,p),flush=True)
    for lab in ('stream','dev'):
        print(lab,collections.Counter(len(p['menus'][u]['pair'])for u in p[lab]),flush=True)

