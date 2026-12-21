"""Pair exact held-out multi-token predictions within revisions before averaging."""
from cl_world_score import *
from cl_delta_report import save,grouped,DEST
from pathlib import Path
import argparse

def locate(model,seed,form,plan='warm',kind='world'):
    hits=list(ROOT.glob(f'runs/{kind}_{model}_{seed}_{form}_{plan}_*/complete.json'))
    assert len(hits)==1,(model,seed,form,plan,hits)
    return hits[0].parent
def read(p):return json.loads(p.read_text())
def summarize(model,form,seeds=SEEDS,plans=PLANS,kind='world'):
    directory=DEST/(kind+'_'+form+'_'+model)
    costs=[];items=[];cases=[];run=[];paired=[];detail=[];pred=[]
    for seed in seeds:
        obs={}
        parent=locate(model,seed,form,'warm',kind)
        for arm in plans:
            path=locate(model,seed,form,arm,kind)
            d=read(path/'complete.json')
            assert d['source']==SHA and d['split']==fp(split(seed))==fp(read(path/'split.json'))
            assert sha(path/'adapter/adapter_model.safetensors')==d['adapter']
            assert d['counts']['steps']==W
            if arm!='warm':assert d['parent_sha']==sha(parent/'complete.json')
            assert d['train']['fp']==fp(stream(seed,arm,form=='linked'))
            fields=dict(model=model,seed=seed,form=form,arm=arm)
            costs.append(dict(**fields,job=path.name,train_s=d['train_s'],total_s=d['total_s'],peak=d['peak_mib'],reload=d.get('reload',0),
                              target=d['train']['scored'],truncated=sum(d['eval'][c]['stats']['truncated']for c in COHORTS),
                              generated=sum(d['eval'][c]['stats']['generated']for c in COHORTS),**d['counts']))
            for c in COHORTS:
                rows=test(seed,c,form=='linked')
                assert d['eval'][c]['fp']==fp(rows)
                q=path/('probe_'+c+'.json')
                assert sha(q)==d['eval'][c]['sha']
                raw=read(q)
                words=raw['words']
                assert report(rows,words)==d['eval'][c]['score']
                for n,(u,w)in enumerate(zip(rows,words)):
                    pred.append(dict(**fields,cohort=c,tag=u['tag'],case=u['id'],split=u['split'],view=u['view'],
                                     prediction=w,canonical=u['y'],matched=norm(w)==norm(u['y']),alias=norm(w)in u['alias']))
                for mode in ('canonical','alias','oracle'):
                    answers=resolved(rows,words)if mode=='oracle'else words
                    vals=assess(rows,answers,'canonical'if mode=='oracle'else mode)
                    cols=keys(vals)
                    stats=by_change(vals)
                    for z in vals:cases.append(dict(**fields,cohort=c,**dict(z,mode=mode)))
                    for v in stats:
                        items.append(dict(**fields,cohort=c,**dict(v,mode=mode)))
                    for splitname,si in macro(vals).items():
                        run.append(dict(**fields,cohort=c,split=splitname,mode=mode,**si))
                        obs[arm,c,mode,splitname]=[v for v in stats if v['split']==splitname]
        for (a,c,mode,splitname),l in obs.items():
            for b in plans:
                if a==b:continue
                r=obs[b,c,mode,splitname]
                assert [v['tag']for v in l]==[v['tag']for v in r]
                small=dict(model=model,form=form,seed=seed,cohort=c,mode=mode,split=splitname,arm=a,control=b)
                for x,y in zip(l,r):detail.append(dict(**small,tag=x['tag'],n=x['n'],**{k:x[k]-y[k] for k in cols}))
                z={k:mean(x[k]-y[k]for x,y in zip(l,r))for k in cols}
                counts={k+sign:sum((x[k]-y[k])*s>1e-8 for x,y in zip(l,r))for k in ('F','R','all5','ordinary')for sign,s in [('_win',1),('_loss',-1)]}
                paired.append(dict(**small,n=len(l),**z,**counts))
    keynames=['model','form','cohort','mode','split','arm']
    agg=list(grouped(run,keynames,cols,True))
    diff=list(grouped(paired,keynames+['control'],cols,True))
    for name,things in [('costs',costs),('means',agg),('runs',run),('revision',items),('cases',cases),('paired',paired),('diff',diff),('gaps',detail),('outputs',pred)]:
        save(directory/(name+'.csv'),things)
    for z in agg:
        if z['mode']!='canonical':continue
        print(z['cohort'],z['split'],z['arm'],*(round(100*z[k],1)for k in ('ordinary','edited','F','R','all5')))
    print('truncated',sum(v['truncated']for v in costs),'of',len(pred),'valid',len(costs))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='olmo1')
    p.add_argument('form',nargs='?',default='direct');a=p.parse_args()
    summarize(a.model,a.form)
