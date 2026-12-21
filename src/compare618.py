"""Assess the direct imitation learning curve, with separately verified raw and legal-command decoders."""
import sqlite3,os,sys,itertools
import contrast615 as sampled
import play617 as all_
from contrast615 import ROOT,Path,put,hx,load,sha,trend,lib,ask,np,write,direct,joint,MEASURES,cost
OUT=ROOT/'results/program/618'
def main(m,fit,mode,*jobs):
    assert len(jobs)==5 and mode in ('open','both')
    ids=dict(zip('DTRAF',jobs))
    cases,rooms,task,arr,summary,refs=sampled.arms(m,{k:ids[k]for k in 'DTR'},fit,'early')
    prompts=ask.data.evaluation()
    ref={};prices={}
    for v in 'AF':
        _,charges,refs['full'+v]=all_.weights.approved(all_.weights.config(m,v),ids[v])
        prices[v]=cost(charges,'seconds')
        ref[v]=[x['budget']for x in charges]
    assert ref['A'][0]==ref['F'][0]and [x['steps']for x in ref['A']]==[x['steps']for x in ref['F']]
    assert sum(x['old']for x in ref['A'])==2126 and not any(x['old']for x in ref['F'])
    assert sum(x['required']for x in ref['F'])==7450
    for row in summary:prices[row['tag']]=dict((k,v)for k,v in row.items()if k.startswith('train_'))
    def enter(tag,w,charge):
        assert [x['case']for x in w]==cases
        y=np.asarray([[int(x[f]) for f in MEASURES]for x in w])
        assert y.shape==(120,len(MEASURES))and (y>=0).all()and (y[:,0]>=y[:,1]).all()
        summary.append(dict(tag=tag,n=len(w),**charge,**dict(zip(MEASURES,map(int,y.sum(0))))))
        arr[tag]=y
    for d in 'om'if mode=='both'else 'o':
        for v in 'DTRAF':
            tag='p'+d+'0'+v
            if tag in arr:continue
            decoder='open'if d=='o'else'menu'
            loader=all_ if v in 'AF'else direct
            a=loader.options(m,v,ids[v],'6','0',decoder)
            x,refs[tag]=loader.certified(a)
            assert all(w['first']==q['reset']and w['mission']==hx(q['q'])for w,q in zip(x,prompts))
            if d=='m':assert not any(w['invalid']for w in x)
            enter(tag,[dict(w,calls=w['steps'])for w in x],prices[v if v in 'AF'else'po0'+v])
        if d=='m':
            rows,_,refs['calls_m']=joint.read(m,fit,'0','syntax','native')
            for v in 'DT':
                selected=[dict(w,calls=1)for w in rows if w['locator']=='hand'and w['arm']==v+'0']
                enter('cm0'+v,selected,prices['co0'+v])
    pairs=[]
    for d in 'om'if mode=='both'else 'o':
        for u,v in ('AF','AR','FR','RD','AD','FD','DT'):
            pairs.append(('p'+d+'0'+u,'p'+d+'0'+v))
        for v in 'DRAF':pairs.append(('c'+d+'0D','p'+d+'0'+v))
        for v in 'DTRAF':
            if d=='m':pairs.append(('pm0'+v,'po0'+v))
    weights,omit=trend.plan(rooms,joint.score.SALT)
    effects=[];decomp=[]
    for x,y in pairs:
        z=arr[x]-arr[y];delta=z.mean(0)
        lo,hi=np.quantile(weights@z,[.025,.975],axis=0);left=omit@z
        for i,k in enumerate(MEASURES):
            effects.append(dict(contrast=x+'-'+y,metric=k,estimate=delta[i],lo=lo[i],hi=hi[i],minimum=left[:,i].min(),
                maximum=left[:,i].max(),larger=int((z[:,i]>0).sum()),smaller=int((z[:,i]<0).sum())))
    for t in sorted(set(task)):
        for tag,y in arr.items():
            z=y[np.array(task)==t]
            assert len(z)==20
            decomp.append(dict(task=t,arm=tag,n=len(z),**dict(zip(MEASURES,map(int,z.sum(0))))))
    p=OUT/m/mode;p.mkdir(parents=True,exist_ok=False)
    files={k:write(p/(k+'.csv'),v)for k,v in [('summary',summary),('effects',effects),('families',decomp)]}
    print('verified',put(p/'checked.json',dict(files=files,inputs=refs,jobs=ids,fit=fit,mode=mode,m=m,
          code={q.name:sha(q)for q in map(Path,[__file__,sampled.__file__,joint.__file__,trend.__file__])},
          job=os.environ['SLURM_JOB_ID'],rooms=len(set(rooms)),tasks=hx(task),keys=hx(cases),K=trend.K)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
