"""360. Audit paired schedules and compare to the actual submissions in 354."""
from witnessselect import modes,code,ROOT,WH,sha,read,write,check
from schoolcheck import outputdir as baseline,access
from schoolscore import results,lookup,raw,available,dump,csvfile
import schoolcheck,sys,numpy as np,time,math
def dst(m,seed,tag):return WH/f'dev_{m}_{seed}_{tag}'
def collect(size,seed,tag,names):
    tick=time.monotonic();seed=int(seed)
    base=baseline('7',4,size,seed)
    z=read(base/'scores.json');original=read(base/'verified.json')
    assert z['files']['verified.json']==sha(base/'verified.json')
    rules=check()
    known=original['arms']['Ball'];old=read(ROOT/'runs'/known['stats']['job']/'train.json')['steps']
    dest=dst(size,seed,tag)
    assert not (dest/'verified.json').exists()
    grade_names=[code(k)for k in names]
    schoolcheck.outputdir=lambda *ignored:dest
    schoolcheck.replay('7',4,size,seed,grade_names)
    a=read(dest/'verified.json')
    for arm in grade_names:
        record=a['arms'][arm]['stats']
        assert record['n']==3016 and record['in_train']==known['stats']['in_train']
        schedule=read(ROOT/'runs'/record['job']/'train.json')['steps']
        assert schedule==old
    print('check',tag,round(time.monotonic()-tick,1))
    return dest
def grade(size,seed,tag,*names):
    seed=int(seed)
    assert len(set(names))==len(names)and set(names)<=set(modes(size))
    d=collect(size,seed,tag,names)
    cur=read(d/'verified.json')['arms']
    base=baseline('7',4,size,seed)
    orig=read(base/'verified.json')['arms']
    v,x,o=raw('7',4);t,f=lookup('7',4)
    prog={'actual':orig['Ball'],**{k:cur[code(k)]for k in names}}
    y,e,n,spent=results(v,{k:cell['queries']for k,cell in prog.items()},t)
    reference=available(size,4)
    prev=np.array([int(r['Ball'])for r in __import__('csv').DictReader((base/'cases.csv').open())])
    assert np.array_equal(y['actual'],prev)
    ids=v['dev'];db=np.array([v['work'][u]['db']for u in ids])
    summary=[];fx=dict(y)
    for k,cell in prog.items():
        rel=k+'_vs_actual'
        nonempty=(1-n[k])*y[k]
        new=(1-reference['attainable'])*y[k]
        summary.append(dict(k=k,**cell['stats'],success=y[k].sum(),exact=y[k].mean(),executable=e[k].sum(),
             nonempty=nonempty.sum(),new=new.sum(),changed=sum(out!=prog['actual']['queries'][u]for u,out in cell['queries'].items())))
        if k!='actual':
            fx[rel]=y[k]-y['actual']
            fx[k+'_nonempty']=nonempty-(1-n['actual'])*y['actual']
            fx[k+'_novel']=new-(1-reference['attainable'])*y['actual']
            fx[k+'_exec']=e[k]-e['actual']
    for k,l in [('short','long'),('easy'+size,'hard'+size),('easy1','easy7'),('short','rand'),('easy'+size,'rand'),('easy'+size,'short')]:
        if k in y and l in y:fx[k+'_vs_'+l]=y[k]-y[l]
    g=dump(d,'groups',db,np.ones(len(ids),bool),fx)
    csvfile(d/'summary.csv',summary)
    csvfile(d/'cases.csv',[dict(uid=u,db=db[j],**{k:r[j]for k,r in fx.items()})for j,u in enumerate(ids)])
    for k in prog:
        z=g[k+'_vs_actual']if k!='actual'else g[k]
        print('outcome',size,k,int(y[k].sum()),round(y[k].mean()*100,3),*[round(z[t]*100,3)for t in ('mean','low','high')])
    print('frozen',size,tag,write(d/'scored.json',dict(calls=spent,grade=sha(ROOT/'src'/'witnessgrade.py'),
        result={q:sha(d/q)for q in ('verified.json','groups.csv','summary.csv','cases.csv')})))
if __name__=='__main__':grade(*sys.argv[1:])
