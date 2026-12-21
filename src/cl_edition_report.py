"""Re-score the identical-sheet comparisons and the earlier-header interventions."""
from cl_edition import *
from cl_delta_report import save,grouped,DEST
from cl_address import load
from itertools import combinations
import argparse

def collect(m,seeds=SEEDS,controls=CONTROLS,label=''):
    costs=[];raw=[];rates=[];pairs=[];trial=[];user=[];effects=[]
    dest=DEST/('edition_'+m+label)
    val=list(SCORES)
    for s in seeds:
        cases=timeline(s);Q=queries(s);Q['keys']=addresses()
        history={}
        for k in controls:
            fields=dict(model=m,seed=s,arm=k)
            f,=ROOT.glob(f'runs/edition_{m}_{s}_{k}_*/complete.json')
            d=load(f);path=f.parent
            assert d['source']==DIGEST and d['population']==fp(population())
            assert all(d[key]==v for key,v in fields.items())
            assert sha(ROOT/'runs'/d['parent']/'complete.json')==d['parent_hash']
            assert all(sha(path/'code'/a)==v for a,v in load(path/'hashes.json').items())
            assert d['counts']['steps']==d['counts']['train']==0
            answers={}
            for name,q in Q.items():
                z=path/(name+'.json');e=d['eval'][name]
                assert sha(z)==e['sha'] and fp(q)==e['fp']
                outputs=load(z)
                assert all(0<len(w)<=48 for w in outputs['ids'])
                assert len(q)==len(outputs['ids'])==len(outputs['words'])
                answers[int(name)if name.isdecimal()else name]=outputs['words']
            keys=answers['keys']
            costs.append(dict(**fields,job=path.name,key_diff=d['key_diff'],v34_diff=d.get('v34_diff',''),
             seconds=d['seconds'],peak_mib=d['peak_mib'],responses=sum(len(v)for v in Q.values()),
             truncated=sum(e['stats']['truncated']for e in d['eval'].values()),**d['counts']))
            store={}
            for t in ED:
                rows=cases[t]
                assert report(rows,answers[t],keys)==d['eval'][str(t)]['scores']
                for i,(r,y)in enumerate(zip(rows,answers[t])):
                    raw.append(dict(**fields,edition=t,fact=r['fact'],style=r['style'],view=r['view'],output=y,truth=r['y'],
                                     correct=int(norm(y)==norm(r['y']))))
                for z in items(rows,answers[t],keys):
                    if z['system']!='direct':continue
                    store[t,z['style'],z['fact']]=z
            test3=cases[3]
            for style in WORDING:
                info=dict(**fields,style=style)
                def score(t):return np.array([[store[t,style,p][h]for h in val]for p in population()])
                a={t:score(t)for t in ED}
                for t in ED:
                    rates.append(dict(**info,edition=t,**dict(zip(val,a[t].mean(0)))))
                def ix(u,h):return u[:,val.index(h)]
                for earlier,later in combinations(ED,2):
                    l,r=a[earlier],a[later];diff=l-r
                    ok=(ix(l,'D')&ix(r,'D')&ix(l,'review')&ix(r,'review')).astype(bool)
                    for condition,msk in [('all',np.ones_like(ok)),('ordinary_archive',ok)]:
                        if not msk.any():continue
                        pairs.append(dict(**info,earlier=earlier,later=later,condition=condition,n=msk.sum(),
                                     **dict(zip(val,diff[msk].mean(0))),both_edited=np.mean((ix(l,'edited')&ix(r,'edited'))[msk]),
                                     old_only=np.mean((ix(l,'edited')&(1-ix(r,'edited')))[msk]),
                                     new_only=np.mean(((1-ix(l,'edited'))&ix(r,'edited'))[msk]),
                                     switched_to_stale=np.mean((ix(l,'edited')&ix(r,'stale'))[msk])))
                    assert np.array_equal(diff,l-r)
                history[k,style]=a
                reads={}
                for rule in READERS:
                    answer=decide(cases,answers,rule,keys)
                    zz=[]
                    for j in range(0,len(test3),5):
                        z=test3[j];panel=test3[j:j+5]
                        if z['style']!=style:continue
                        metrics=scores(answer[j:j+5],[x['y']for x in panel])
                        user.append(dict(**info,rule=rule,fact=z['fact'],**metrics))
                        zz.append([metrics[h]for h in val])
                    reads[rule]=r=np.array(zz)
                    assert r.shape==(82,len(val))
                    if rule=='direct':assert np.array_equal(r,a[3])
                    trial.append(dict(**info,rule=rule,**dict(zip(val,r.mean(0)))))
                for rule,x in reads.items():
                    for base in ('direct','reviewonly','external','sheet2','sheet3'):
                        if base==rule:continue
                        effects.append(dict(**info,rule=rule,base=base,**dict(zip(val,(x-reads[base]).mean(0)))))
    measures=['n','both_edited','old_only','new_only','switched_to_stale']
    cross=[]
    for r in pairs:
        if r['condition']!='all':continue
        for u in pairs:
            if u['arm']==r['arm'] or any(u[j]!=r[j]for j in ('model','seed','style','earlier','later','condition')):continue
            cross.append(dict(r,reference=u['arm'],**{key:r[key]-u[key]for key in (*measures,*val)}))
    for k,v in [('cost',costs),('raw',raw),('items',user)]:save(dest/(k+'.csv'),v)
    for k,v,cols,stats in [('performance',rates,['edition'],val),('reader',trial,['rule'],val),('gains',effects,['rule','base'],val),
          ('difference',pairs,['earlier','later','condition'],val+measures),('change',cross,['reference','earlier','later','condition'],val+measures)]:
        if not v:continue
        z=list(grouped(v,['model','arm','style',*cols],stats,True))
        save(dest/(k+'.csv'),v);save(dest/(k+'_means.csv'),z)
        for r in z:
            if r['style']!='familiar':continue
            if k=='performance':print(r['arm'],r['edition'],*(round(100*r[j],1)for j in ('D','edited','F','R','J')))
            elif k=='difference'and r['condition']=='all'and(r['earlier'],r['later'])==(1,3):
                print(r['arm'],'1-3',*(round(100*r[j],1)for j in ('edited','edited_min','edited_max','switched_to_stale')))
            elif k=='reader'and r['arm']=='other':print(k,r['rule'],*(round(100*r[j],1)for j in ('D','edited','F','R','J')))
    print('verified',len(costs),'checkpoints',sum(c['responses']for c in costs),'generations',
          sum(c['truncated']for c in costs),'truncated','largest discrepancy',max(max(c['key_diff'],c['v34_diff']or 0)for c in costs))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('--trial',action='store_true')
    a=p.parse_args()
    if a.trial:collect(a.model,(11,),('other',),'_trial')
    else:collect(a.model)
