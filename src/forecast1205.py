"""Freeze the cross-adviser forecasts before any proposed-program student is evaluated."""
from pathlib import Path
import os,sys,sqlite3
import numpy as np
from bxproof import ROOT,load,sha,freeze
import propose1205 as p
from propose1205 import OUT,PAST,PLAN,MODELS,CORPORA,hx
RECIPIENTS=('o37','qwen3')
ADVICE=OUT/'proposals.json'
TABLE=OUT/'forecast.json'
CHECK=OUT/'verified.json'
def encoding(native,prop):
    native=np.asarray(native,dtype=int)
    win,_,valid=np.asarray(prop,dtype=int)[:,:3].T
    assert set(win)<=set((0,1))and set(valid)<=set((0,1))and np.all(win<=valid)
    assert native.shape==win.shape and set(native)<=set((0,1))
    return 3*native+win+valid
def contrasts(record,m):
    outcomes={}
    for v in record['runs'].values():
        model,seed,side,dose,mode=v['args']
        if model!=m:continue
        assert seed=='119301'and mode=='cue'
        y=np.asarray(v['outcomes'],dtype=float)[:,:,0]
        assert (side,dose)not in outcomes
        outcomes[side,dose]=y
    assert len(outcomes)==4
    return np.mean([outcomes[t,'298']-outcomes[t,'0']for t in ('L','R')],axis=0)*100
def fit(m,train):
    references={v['model']:v['outcomes']for v in train['proposals'].values()}
    delta=contrasts(train,m)
    assert delta.shape==(1063,3)
    code=np.concatenate([encoding(train['correct'][m],references[z])for z in RECIPIENTS])
    y=np.concatenate([delta[:,i]for i in (1,2)])
    assert code.shape==y.shape==(2126,)
    status=code%3==2
    coarse=[float(y[status==i].mean())for i in range(2)]
    means=[];counts=[]
    for i in range(6):
        bucket=y[code==i]
        counts.append(len(bucket))
        means.append(float(bucket.mean())if len(bucket)else coarse[int(i%3==2)])
    assert np.isclose(np.average(means,weights=counts),np.mean(y))
    return dict(average=float(y.mean()),coarse=coarse,means=means,counts=counts,
                root=coarse[0]/(coarse[0]-coarse[1])if coarse[0]!=coarse[1]else None)
def predict(fitted,code):
    counts=np.bincount(code,minlength=6)
    assert len(counts)==6
    frac=float((code%3==2).mean())
    values=fitted['coarse']
    return dict(n=len(code),accuracy=100*frac,counts=counts.tolist(),zero=0.,constant=fitted['average'],
                accuracy_only=(1-frac)*values[0]+frac*values[1],conditional=float(np.average(fitted['means'],weights=counts)))
def table(proposals,old):
    assert old['views']==['none',*RECIPIENTS] and old['columns'][0]=='success'
    models={};cells={}
    for m in RECIPIENTS:
        train=old['corpora']['spider']
        coefs=models[m]=fit(m,train)
        for corpus in CORPORA:
            data=old['corpora'][corpus]
            for adviser,pr in proposals.items():
                a=pr['outcomes'][corpus]
                if len(a[0])>3:assert np.array_equal(np.array(a)[:,3],data['empty'])
                code=encoding(data['correct'][m],a)
                pred=predict(coefs,code)
                key='/'.join([corpus,m,adviser])
                cells[key]=pred
                print(key,*[round(pred[s],2)for s in ('accuracy','constant','accuracy_only','conditional')],flush=True)
    return dict(fit=models,cells=cells)
def sources():
    return {str(f.relative_to(ROOT)):sha(f)for f in (Path(__file__),PLAN,Path(p.__file__),PAST,ROOT/'src/bxproof.py')}
def bank(tags):
    advice,proposals=p.collect(tags)
    forecasts=table(proposals,load(PAST))
    if ADVICE.exists():assert advice==load(ADVICE)
    else:freeze(ADVICE,advice)
    data=dict(tags=tags,proposals=proposals,sources=sources(),digest=sha(ADVICE),predictions=forecasts)
    job=os.environ['SLURM_JOB_ID']
    if TABLE.exists():
        first=load(TABLE)
        assert first.pop('job')!=job and first==data
        freeze(CHECK,dict(job=job,receipt=sha(TABLE),forecasts=hx(forecasts),digest=sha(ADVICE)))
    else:freeze(TABLE,dict(data,job=job))
def verified():
    proof=load(CHECK);bank=load(TABLE)
    assert sha(TABLE)==proof['receipt']and proof['job']!=bank['job']and bank['sources']==sources()
    assert sha(ADVICE)==proof['digest']==bank['digest'] and hx(bank['predictions'])==proof['forecasts']
    return bank
def test():
    raw=load(PAST);data=raw['corpora']['spider']
    for m in RECIPIENTS:
        estimates=fit(m,data)
        print(m,estimates)
        x=contrasts(data,m);assert np.isclose(x[:,1:].mean(),estimates['average'])
        for i,n in enumerate(RECIPIENTS):
            cols=next(v['outcomes']for v in data['proposals'].values()if v['model']==n)
            predicted=predict(estimates,encoding(data['correct'][m],cols))
            truth=100*np.mean(data['correct'][n])
            assert np.isclose(predicted['accuracy'],truth)
    assert encoding([0,0,0,1,1,1],[[0,0,0],[0,0,1],[1,1,1]]*2).tolist()==list(range(6))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='bank':bank(sys.argv[2:])
    else:raise ValueError(sys.argv[1])
