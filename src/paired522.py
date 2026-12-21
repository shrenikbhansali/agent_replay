"""Repeat the original grade under an additional exact, same-device initialization check."""
import sqlite3,sys,os,math,json
import seal503 as seal
from seal503 import ROOT,Path,sha,put,load,hx,IDS,ORDERS
from collections import Counter
PARENT=ROOT/'results/program/522'
BATCH=PARENT/'503'
PLAN=ROOT/'notes/522_pre.md'
m='olmo7'
def dest(reader,o):
    assert reader==m and o in ORDERS
    return BATCH/m/('order'+o)
def pins():
    return {str(f.relative_to(ROOT)):sha(f)for f in [Path(__file__),PLAN,*[ROOT/('src/'+k+'.py')for k in
            ('seal503','score503','audit514','seal511','run503')]]}
def equal(meta):
    assert {v['device']for v in meta['proof'].values()}=={'NVIDIA H200'}
    assert len({v['first']for v in meta['proof'].values()})==1
    assert all(v==[0,0]for v in meta['early'].values())
def verify(o,jobs):
    import seal511
    assert len(jobs)==6 and all(k.isnumeric()for k in jobs)
    old,original,_=seal.locked(m,o)
    seal.root=dest
    seal511.run('503',m,o,*jobs)
    root,meta,_=seal.locked(m,o)
    equal(meta)
    assert {k for k in IDS if original['proof'][k]['job']==meta['proof'][k]['job']}==set('ABR')
    assert all(original['proof'][k]['history']==meta['proof'][k]['history']for k in IDS)
    print(put(root/'paired.json',dict(old=sha(old/'seal.json'),new=sha(root/'seal.json'),pins=pins(),
        job=os.environ['SLURM_JOB_ID'],ids=jobs)))
def grade(o):
    seal.root=dest
    root,meta,_=seal.locked(m,o)
    claim=load(root/'paired.json')
    equal(meta)
    assert claim['pins']==pins() and claim['new']==sha(root/'seal.json')
    import score503
    score503.run(m,o)
def inspect():
    import audit514 as a
    a.BASE=PARENT
    for o in ('7','8'):
        d=dest(m,o);q=load(d/'paired.json')
        assert q['pins']==pins()
        equal(load(d/'seal.json'))
    a.summarize('503',m,('7','8'))
def adapter(j,h):
    [f]=(ROOT/'runs').glob('storage503_*_'+j+'/stage1.safetensors')
    assert sha(f)==h
    from safetensors.numpy import load_file
    return load_file(str(f))
def measure(o):
    import numpy as np
    root,info,p=seal.locked(m,o);proof=info['proof'];w=[]
    for group,kind in [('SEK','H100'),('ABR','H200')]:
        docs=[proof[k]for k in group];assert all(kind in v['device']for v in docs)
        assert len({v['first']for v in docs})==1
        assert len({hx(p[k][:2])for k in group})==1
        w.append(adapter(docs[0]['job'],docs[0]['first']))
    a,b=w;assert set(a)==set(b)
    sums=Counter()
    for k in a:
        x,y=a[k].astype('float64'),b[k].astype('float64')
        sums.update(n=x.size,diff=int(np.count_nonzero(x!=y)),squared=float(np.square(x-y).sum()),norm=float(np.square(x).sum()))
        sums['max']=max(float(sums['max']),float(np.abs(x-y).max()))
    mismatch=[]
    for j in (0,1):
        x=p['S'][j];y=p['A'][j]
        assert sorted(x)==sorted(y)
        mismatch.append(dict(stage=j,n=len(x),messages=sum(x[i][0]!=y[i][0]for i in x),tokens=sum(x[i][2]!=y[i][2]for i in x)))
    sums['relative']=math.sqrt(sums['squared']/sums['norm'])
    print(o,sums,mismatch)
    print(put(PARENT/('compare'+o+'.json'),dict(order=o,values=sums,first=mismatch,seal=sha(root/'seal.json'),pins=pins())))
if __name__=='__main__':
    os.umask(0o077)
    mode=sys.argv[1]
    if mode=='verify':verify(sys.argv[2],sys.argv[3:])
    elif mode=='grade':grade(sys.argv[2])
    elif mode=='inspect':inspect()
    elif mode=='measure':
        for j in ('7','8'):measure(j)
    else:raise ValueError(mode)
