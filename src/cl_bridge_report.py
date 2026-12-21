"""Rebuild all prompts and cross-edition, cross-cue contrasts and compare directly with 149."""
from cl_bridge import *
from cl_delta_report import save,grouped,DEST
from cl_address import load
import argparse
FIELDS=('key_match','decoy',*SCORES)

def collect(m='olmo1',seeds=SEEDS,forks=FORKS,label=''):
    dest=DEST/('bridge_'+m+label)
    costs=[];raw=[];cases=[];pairs=[];editions=[];sensitivity=[]
    for s,k in product(seeds,forks):
        base=dict(model=m,seed=s,arm=k)
        f,=ROOT.glob(f'runs/bridge_{m}_{s}_{k}_*/complete.json')
        b,=ROOT.glob(f'runs/edition_{m}_{s}_{k}_*/complete.json')
        d,a=load(f),load(b)
        assert d['source']==DIGEST and d['population']==fp(population())and d['parent']==a['parent']
        assert sha(ROOT/'runs'/d['parent']/'complete.json')==d['parent_hash']==a['parent_hash']
        assert all(d[h]==a[h]==v for h,v in base.items())
        assert all(sha(f.parent/'code'/x)==y for x,y in load(f.parent/'hashes.json').items())
        assert d['counts']['train']==d['counts']['steps']==0
        def read(tag,q):
            path=f.parent/(tag+'.json')
            e=d['eval'][tag]
            assert e['fp']==fp(q)and e['sha']==sha(path)
            x=load(path)
            assert all(0<len(v)<=48 for v in x['ids'])
            assert len(x['ids'])==len(q)==len(x['words'])
            return x['words']
        def compare(tag,old,values):
            path=b.parent/(old+'.json')
            assert a['eval'][old]['sha']==sha(path)and a['eval'][old]['fp']==d['eval'][tag]['fp']
            prev=load(path)['words']
            return sum(x!=y for x,y in zip(prev,values,strict=True))
        keys=read('keys',addresses())
        diffs=dict(key_changes=compare('keys','keys',keys))
        per={}
        for t in DATES:
            table={}
            fields=dict(**base,t=t)
            for c in CUES:
                name=str(t)+'_'+c
                q=prompted(s,t,c,keys)
                vals=read(name,q)
                table[c]=vals
                if c=='raw':diffs['raw_changes_'+str(t)]=compare(name,str(t),vals)
                for r,w in zip(timeline(s)[t],vals,strict=True):
                    raw.append(dict(**fields,cue=c,fact=r['fact'],style=r['style'],view=r['view'],y=r['y'],output=w))
            for c in SYSTEMS:
                v=response(s,t,c,table,keys)
                scores_=list(score_case(s,t,v,keys));per[t,c]=scores_
                stats={h:float(np.mean([r[h]for r in scores_ if r['style']=='familiar']))for h in FIELDS}
                assert stats==d['scores'][str(t)+'_'+c]
                for z in scores_:
                    cases.append(dict(**fields,cue=c,**z))
                    if c=='resolver' and z['key_match']:assert z['J']==z['D']
            for c in SYSTEMS:
                for comp in dict.fromkeys(['raw','repeat','gold','post']):
                    if c==comp:continue
                    for r,w in zip(per[t,c],per[t,comp],strict=True):
                        assert (r['fact'],r['style'])==(w['fact'],w['style'])
                        pairs.append(dict(**fields,cue=c,control=comp,style=r['style'],fact=r['fact'],
                                          **{h:r[h]-w[h]for h in FIELDS}))
        for c in SYSTEMS:
            for i,(r,w)in enumerate(zip(per[1,c],per[3,c],strict=True)):
                assert (r['fact'],r['style'])==(w['fact'],w['style'])
                before=per[1,'raw'][i]['edited']-per[3,'raw'][i]['edited']
                editions.append(dict(**base,cue=c,style=r['style'],fact=r['fact'],earlier=r['edited'],recent=w['edited'],
                     delta=r['edited']-w['edited'],shrink=before-r['edited']+w['edited'],
                     both_D=r['D']*w['D'],both_review=r['review']*w['review'],both_edit=r['edited']*w['edited']))
        costs.append(dict(**base,job=f.parent.name,**diffs,seconds=d['seconds'],peak_mib=d['peak_mib'],
              responses=82+2*820*len(CUES),truncated=sum(e['stats']['truncated']for e in d['eval'].values()),**d['counts']))
    save(dest/'costs.csv',costs);save(dest/'outputs.csv',raw)
    for name,rows,q,fields in [
        ('rates',cases,['t'],FIELDS),('effects',pairs,['t','control'],FIELDS),
        ('editions',editions,[],['earlier','recent','delta','shrink','both_D','both_review','both_edit'])]:
        cols=['model','arm','style','cue',*q]
        run=list(grouped(rows,cols+['seed'],fields))
        assert all(r['n_runs']==82 for r in run)
        summary=list(grouped(run,cols,fields,True))
        assert all(r['n_runs']==len(seeds)for r in summary)
        save(dest/(name+'_items.csv'),rows);save(dest/(name+'.csv'),run);save(dest/(name+'_means.csv'),summary)
        if name=='rates':
            for z in summary:
                if z['style']=='familiar' and z['t']==3 and z['arm']=='other':
                    print(z['cue'],*[round(z[k]*100,1)for k in ('D','F','R','J','decoy')])
    print('checked',len(costs),len(raw),sum(z['truncated']for z in costs))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='olmo1');p.add_argument('--trial',action='store_true')
    a=p.parse_args()
    if a.trial:collect(a.model,(11,),('other',),'_trial')
    else:collect(a.model)
