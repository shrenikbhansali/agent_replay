"""Full trajectories and paired sensitivity on the 15-task SuperNI training-source panel."""
import sqlite3,sys,os,time,collections,functools
import matrix575 as mx
from matrix575 import ROOT,Path,sha,hx,load,put,base,CODES,ORDERS,MODELS,DRAWS,TASKS,NS,json
from audit514 import sheet,write
from audit533 import CONTRASTS
import numpy as np
OUT=ROOT/'results/program/576'
def ingest(a,keys,ref):
    from score503 import score
    loc,p,z,old,preds=mx.locked(a)
    prior=mx.prev.dest(a.m,a.o,a.draw)
    grade=load(prior/'graded.json')
    assert p['training']==grade['seal']and sha(prior/'items.csv')==grade['files']['items.csv']
    orig={(r['policy'],int(r['stage']),r['id']):float(r['score'])for r in sheet(prior/'items.csv')}
    assert len(orig)==4*1392
    scores=np.zeros((4,16,15,24));metrics=[];dif=[]
    seq=ORDERS[a.o];assert seq[-1]=='task875'and seq[:14].count('task875')==0
    for j,v in enumerate(CODES):
        for i in range(16):
            signal=old[v][i]if i in (0,15)else preds[z['proof']['assignment'][v+'-'+str(i)]]
            assert len(signal)==360
            count=collections.Counter()
            for k,t in enumerate(TASKS):
                outs=[];cuts=[];toks=[]
                for n,b in enumerate(keys[t]):
                    y,ni,no,cut=signal[b]
                    r=score(t,y,ref[b])
                    assert 0<=r<=1
                    scores[j,i,k,n]=r
                    if b in old[v][i]:
                        w,length,_,_=old[v][i][b]
                        assert length==ni
                        was=orig[v,i,b]
                        if i==0 or i==15:assert abs(r-was)<1e-12
                        count.update(n=1,changed=int(y!=w),score_changed=int(abs(was-r)>1e-10),
                                           score_shift=r-was,absolute_shift=abs(r-was))
                    cuts.append(cut);outs.append(no);toks.append(ni)
                metrics.append(dict(order=a.o,draw=a.draw,policy=v,stage=i,task=t,position=seq.index(t)+1,
                         n=24,score=scores[j,i,k].mean(),inputs=sum(toks),outputs=sum(outs),capped=sum(cuts)))
            if i not in (0,15):
                assert count['n']==48
                dif.append(dict(order=a.o,draw=a.draw,policy=v,stage=i,**count))
    return scores,metrics,dif,dict(seal=sha(loc/'seal.json'),original=sha(prior/'graded.json'),generation=z['seconds'])
def aggregate(z,o):
    # Keep the same global task index through the analysis so the same prompts receive the same bootstrap weights.
    seq=ORDERS[o];p=np.asarray([seq.index(t)+1 for t in TASKS]);j=np.arange(15)
    assert set(p)==set(range(1,16)) and seq[-1]=='task875'
    assert z.shape==(16,15,24)
    diagonal=z[p,j];before=z[p-1,j]
    def val(arr,mask):
        assert mask.sum()and arr.shape==(15,24)
        return np.where(mask[:,None],arr*(15/mask.sum()),0)
    out={}
    for i in range(1,16):
        out['seen'+str(i)]=val(z[i],p<=i)
        out['all'+str(i)]=z[i]
    out['area14']=np.mean([out['seen'+str(i)]for i in range(1,15)],0)
    out['area15']=np.mean([out['seen'+str(i)]for i in range(1,16)],0)
    out['prior13']=val(z[14],p<14)
    out['after15']=val(z[15],p<=14)
    out['change']=out['after15']-out['seen14']
    out['bwt14']=val(z[14]-diagonal,p<14)
    out['bwt15']=val(z[15]-diagonal,p<15)
    out['fwt14']=val(before-z[0],(p>1)&(p<=14))
    out['fwt15']=val(before-z[0],p>1)
    out['immediate14']=val(diagonal,p<=14)
    out['immediate15']=diagonal
    out['nonclass14']=val(z[14],np.asarray([t not in base.CLASS for t in TASKS]))
    out['nonclass15']=val(z[15],np.asarray([t not in base.CLASS for t in TASKS]))
    assert abs(out['after15'].mean()-out['bwt15'].mean()-out['immediate14'].mean())<1e-12
    return out
def run(m):
    from score503 import score,test,WHEELS,EVAL,HIDDEN,PROBE,public
    assert m in MODELS and CODES==('CL','DL','CH','DH')
    tic=time.monotonic()
    for o in ORDERS:
        for b in DRAWS:
            a=mx.config(m,o,b)
            loc=mx.folder(a)
            assert sha(loc/'predictions.json')==load(loc/'seal.json')['pred']
    test();src=public(PROBE);ref=public(HIDDEN)
    keys={t:sorted(r['id']for r in src[t])for t in TASKS}
    assert len(ref)==360 and set(ref)=={k for row in keys.values()for k in row}
    mats=[];packed=[];trajectory=[];pairs=[];seals={};names=None;order_names=tuple(ORDERS)
    assert order_names==('7','8')
    for b in DRAWS:
        by=[];history=[]
        for o in order_names:
            a=mx.config(m,o,b)
            z,metrics,dif,pin=ingest(a,keys,ref)
            history.append(z);trajectory.extend(metrics);pairs.extend(dif);seals[b+o]=pin
            group=[]
            for mat in z:
                values=aggregate(mat,o)
                if names is None:names=list(values)
                assert names==list(values)
                group.append(list(values.values()))
            by.append(group)
            print('verified',m,o,b,round(time.monotonic()-tic,1),flush=True)
        mats.append(history);packed.append(by)
    raw=np.asarray(mats);arr=np.asarray(packed)
    assert raw.shape==(3,2,4,16,15,24)and arr.shape==(3,2,4,len(names),15,24)
    assert np.ptp(raw[:,:,:,0],axis=(0,1,2)).max()<1e-12
    rng=np.random.default_rng(10533)
    w=rng.multinomial(24,np.full(24,1/24),(10000,15)).reshape(10000,-1)/360
    main={'seen14','after15','change','prior13','area14','area15','bwt14','bwt15','fwt14','fwt15','nonclass14','nonclass15','immediate14','immediate15','all15'}
    totals=[];effects=[];intervals=[];parts=[]
    for b,rows in zip((*DRAWS,'average'),(*arr,arr.mean(0))):
        for o,cell in zip((*order_names,'average'),(*rows,rows.mean(0))):
            meta=dict(draw=b,order=o)
            for v,a in zip(CODES,cell):
                totals.append(dict(**meta,policy=v,**dict(zip(names,a.mean((1,2))))))
            for contrast,coefs in CONTRASTS.items():
                v=np.tensordot(coefs,cell,axes=1)
                y=v.mean((1,2))
                effects.append(dict(**meta,contrast=contrast,**dict(zip(names,y))))
                if b=='average'and o=='average':
                    vals=w@v.reshape(len(v),-1).T
                    lo,hi=np.quantile(vals,[.025,.975],axis=0)
                    for l,k in enumerate(names):
                        intervals.append(dict(contrast=contrast,metric=k,estimate=y[l],lo=lo[l],hi=hi[l]))
                    x=np.tensordot(coefs,raw.mean((0,1)),axes=1)[:, :, :].mean(2)
                    ix=[k for k,t in enumerate(TASKS)if t!='task875']
                    for row,key in [(14,'seen14'),(15,'after15')]:
                        assert abs(x[row,ix].mean()-y[names.index(key)])<1e-10
                        for i in ix:
                            parts.append(dict(contrast=contrast,metric=key,task=TASKS[i],effect=x[row,i],
                                excluding_task=x[row,[j for j in ix if i!=j]].mean()))
    # The original final estimates must still be recovered exactly, including all uncertainty weights.
    root=mx.prev.BASE/m/'summary'
    old=sheet(root/'intervals.csv')
    for r in old:
        if r['endpoint']!='old':continue
        [y]=[x for x in intervals if x['metric']=='after15'and x['contrast']==r['contrast']]
        assert all(abs(float(r[k])-y['estimate'if k=='mean'else k])<1e-10 for k in ('mean','lo','hi'))
    out=OUT/m;out.mkdir(parents=True,exist_ok=False)
    records={k:write(out/(k+'.csv'),z)for k,z in dict(matrix=trajectory,overlap=pairs,totals=totals,
                                                           effects=effects,intervals=intervals,parts=parts).items()}
    files=[Path(__file__),ROOT/'src/audit514.py',ROOT/'src/audit533.py',WHEELS,EVAL,root/'intervals.csv']
    print('done',put(out/'verified.json',dict(model=m,inputs=seals,files=records,
                  pins={t.name:sha(t)for t in files},job=os.environ['SLURM_JOB_ID'])))
    for v in intervals:
        if v['contrast']=='DH-CH'and v['metric']in main:
            print(v['metric'],*(round(100*v[k],2)for k in ('estimate','lo','hi')))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
