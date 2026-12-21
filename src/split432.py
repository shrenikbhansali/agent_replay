"""Only public drafts and one success archive appear in the model process."""
from pair423 import ROOT,OUT as PRIOR,HOME,NS,mark,basefiles,pairs,fold,fixed,contexts,winner,read,write,sha
OUT=HOME/'pending432'
PUB=PRIOR/'menus.json'
SEEDS=(4321,4322,4323)
SIZES=('7','1')
WAYS=('all','half')
def package():
    return basefiles()+[ROOT/'src'/'split432.py',ROOT/'notes'/'432_pending_sql_pre.md']
def codes():
    return {p.name:sha(p)for p in package()}
def release(k,way):
    assert k in SEEDS and way in WAYS
    return OUT/f'accepted_{k}_{way}.json'
def load(k,way):
    path=release(k,way);h=read(path);v=read(PUB)
    assert v['mark']==mark()and h['files']==codes()and h['study']==432 and h['run']==k and h['way']==way
    assert set(h)=={'menus','study','run','wins','files','way'}and h['menus']==sha(PUB)
    U=v['stream'];T=v['dev'];ms=v['menus'];A=h['wins']
    assert len(U)==5747 and len(T)==1244 and len(set(U+T))==6991
    assert set(A)<=set(U)and all(A[u]in ms[u]['pair']for u in A)
    return NS(ids=U+T,U=U,T=T,A=A,ms=ms,W=v['task'],pub=sha(PUB),release=sha(path))
def study(s,arm,seed,way):
    assert s in SIZES and arm in ('D','M','B')and int(seed)in SEEDS and way in WAYS
    return NS(study=432,generator='7',s=s,arm=arm,seed=int(seed),way=way,epochs=2,batch=16,peak=1.e-4,rank=8)

