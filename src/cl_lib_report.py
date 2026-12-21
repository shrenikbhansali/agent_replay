"""Verify all probes and compute paired, equal-API estimates for study 139."""
from cl_lib import *
from cl_lib_score import *
from cl_delta_report import grouped,save,DEST
import argparse

def locate(m,s,p):
    q,=ROOT.glob(f'runs/lib_{m}_{s}_{p}_*/complete.json')
    return q.parent
def read(p):return json.loads(p.read_text())
def subsetrows(cohort,item):
    yield 'all'
    for k in ('lib','direction','position'):yield item[k]
    if cohort=='new':
        if not item['collision']:yield 'no_collision'
        if item['direction']=='drop':yield 'drop_collision' if item['collision']else 'drop_other'

def collect(model='olmo1',plans=PLANS,seeds=SEEDS):
    directory=DEST/('lib_'+model)
    costs=[];items=[];runs=[];contrast=[];detail=[]
    for s in seeds:
        parent=locate(model,s,'warm')
        reg={x['api']:x for x in split(s)['new']}
        aug=stream(s,'generate')[0]
        hit={x['key']for x in aug if x['view']=='synthetic'and x['y']==answer(reg[x['key']]['live'])}
        assert all(reg[x]['direction']=='drop'for x in hit)
        reference={}
        for p in plans:
            path=locate(model,s,p)
            z=read(path/'complete.json')
            assert z['adapter']==sha(path/'adapter/adapter_model.safetensors')
            assert z['source']==SHA and fp(split(s))==z['split']==fp(read(path/'split.json'))
            assert z['counts']['steps']==W and z['train']['fp']==fp(stream(s,p)[0])
            assert z['curve']==sha(path/'curve.npy')
            assert z['model']==model and z['seed']==s and z['plan']==p
            assert all(sha(path/'code'/k)==v for k,v in read(path/'hashes.json').items())
            if p!='warm':assert z['parent_sha']==sha(parent/'complete.json')
            f=dict(model=model,seed=s,plan=p)
            costs.append(dict(**f,job=path.name,train_s=z['train_s'],total_s=z['total_s'],peak=z['peak_mib'],reload=z.get('reload',0),
                        target=z['train']['scored'],truncated=sum(z['eval'][c]['stats']['truncated']for c in COHORTS),
                        generated=sum(z['eval'][c]['stats']['generated']for c in COHORTS),**z['counts']))
            for c in COHORTS:
                rows=test(s,c)
                raw=path/('probe_'+c+'.json')
                assert z['eval'][c]['fp']==fp(rows)and z['eval'][c]['sha']==sha(raw)
                d=read(raw)
                assert len(rows)==len(d['ids'])==len(d['words'])
                assert all(0<len(x)<=96 for x in d['ids'])
                assert z['eval'][c]['score']==report(rows,d['words'])
                for x,w in zip(rows,d['words']):
                    detail.append(dict(**f,cohort=c,api=x['key'],style=x['style'],view=x['view'],truth=x['y'],generated=w,correct=int(parse(x['y'])==parse(w))))
                for r in byitem(rows,d['words']):
                    a=dict(**f,cohort=c,**r,collision=int(r['api']in hit))
                    items.append(a)
                    reference[c,r['style'],p,r['arm'],r['api']]=a
        pairs=[('other','blank'),('generate','other'),('generate','unchanged'),('generate','repeat'),
               ('generate','blank'),('mixed','other'),('other','warm'),('blank','warm')]
        for c,style in product(COHORTS,['known','new']):
            cols=['model','seed','cohort','style','subset']
            names=[x['api']for x in split(s)[c]]
            filters=defaultdict(list)
            for name in names:
                for kind in subsetrows(c,reference[c,style,'warm','direct',name]):filters[kind].append(name)
            get=lambda p,a,v:reference[c,style,p,a,v]
            for sub,ids in filters.items():
                design=dict(model=model,seed=s,cohort=c,style=style,subset=sub)
                for p,a in product(plans,['direct','resolve']):
                    data=[get(p,a,v)for v in ids]
                    runs.append(dict(**design,plan=p,arm=a,count=len(ids),**{m:np.mean([u[m]for u in data])for m in METRICS}))
                for p,o in pairs:
                    if p not in plans or o not in plans:continue
                    for condition in ('full','both_default'):
                        common=[k for k in ids if condition=='full'or(get(p,'direct',k)['D']and get(o,'direct',k)['D'])]
                        if not common:continue
                        stat=dict(**design,plan=p,base=o,condition=condition,count=len(common))
                        for m in METRICS:
                            l=np.array([get(p,'direct',v)[m]for v in common]);r=np.array([get(o,'direct',v)[m]for v in common])
                            stat[m]=(l-r).mean()
                            stat[m+'_win']=int((l>r).sum());stat[m+'_loss']=int((l<r).sum())
                        contrast.append(stat)
    cols.remove('seed')
    means=list(grouped(runs,cols+['plan','arm'],['count',*METRICS],True))
    diff=list(grouped(contrast,cols+['plan','base','condition'],['count',*METRICS],True))
    for k,v in [('costs',costs),('items',items),('raw',detail),('runs',runs),('means',means),('paired',contrast),('diff',diff)]:
        if v:save(directory/(k+'.csv'),v)
    for p in plans:
        print(p,'D/F/R/J/edited/local on A and B')
        vals=[next(r for r in means if r['plan']==p and r['arm']=='direct'and r['style']=='known'and r['subset']=='all'and r['cohort']==c) for c in COHORTS]
        print(*[round(100*r[h],1)for r in vals for h in ['D','F','R','J','edited','local']])
    for r in diff:
        if r['cohort']=='new'and r['subset']=='all'and r['style']=='known'and r['condition']=='full':
            print(r['plan'],r['base'],*[round(100*r[h],1)for h in ['D','F','R','J','edited','local','F_min','F_max']])
    print('verified',len(costs),'jobs,',len(items),'API probes,',len(detail),'predictions,',sum(x['truncated']for x in costs),'truncated')
if __name__=='__main__':collect()

