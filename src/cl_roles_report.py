"""Verify raw multi-token outputs, old/new obligations and paired recovery by subject."""
from cl_consolidate_score import *
from cl_delta_report import save,grouped,DEST
from cl_address import load
from itertools import product
import csv,argparse
from cl_roles import NEWARMS,TIME,CROSS,BASE,edited
import cl_consolidate_report as original

def directories(m,s,k):
    if k=='warm':return original.directories(m,s,k)
    f,=ROOT.glob(f'runs/roles_{m}_{s}_{k}_*/complete.json')
    return f.parent
def verify(m,s,k,source):
    path=directories(m,s,k);d=load(path/'complete.json')
    assert d['population']==fp(selected())==POP and d['source']==SHA
    assert s==d['seed']and m==d['model']and k==d['method']
    assert all(sha(path/'code'/a)==b for a,b in load(path/'hashes.json').items())
    assert d['adapter']==sha(path/'adapter/adapter_model.safetensors')
    arr=np.load(path/'curve.npy')
    assert sha(path/'curve.npy')==d['curve'] and np.isfinite(arr).all()and arr.shape==(N,2)
    assert source[s,k]['sha']==d['train']['fp']
    assert d['counts']['steps']==d['train']['batches']==N and d['train']['rows']==B*N
    assert d['counts']['train']==d['train']['tokens'] and d['counts']['train_padded']==d['train']['pad']
    if k!='warm':
        parent=directories(m,s,'warm')
        assert d['parent']==parent.name and d['parent_sha']==sha(parent/'complete.json')
        assert load(parent/'hashes.json').items()<=load(path/'hashes.json').items()
        assert d['reload']<.2
    ev=d['eval']
    raw=path/'answers.json'
    assert sha(raw)==ev['sha']
    a=load(raw);outputs=a['words']
    assert len(outputs)==len(a['ids'])==len(tests(s))==ev['stats']['rows']
    assert all(0<len(x)<=48 for x in a['ids'])
    assert fp(tests(s))==ev['items']and fp([x['text']for x in tests(s)])==ev['prompt']
    assert fp(references(s,k))==ev['reference']
    rows=list(assess(s,k,outputs))
    assert means(s,k,outputs)==ev['scores']
    assert len(rows)==2*2*256
    expense=dict(model=m,seed=s,method=k,job=path.name,seconds=d['total_s'],train_s=d['train_s'],eval_s=ev['seconds'],
                 peak_mib=d['peak_mib'],reload=d.get('reload',0.),target_tokens=d['train']['scored'],responses=len(outputs),
                 truncated=ev['stats']['truncated'],**d['counts'])
    return rows,outputs,expense

def collect(m='olmo1'):
    dest=DEST/('roles_'+m)
    source={(int(x['seed']),x['method']):x for x in csv.DictReader(open(DEST/'roles_check.csv'))}
    old={(int(x['seed']),x['method']):x for x in csv.DictReader(open(DEST/'consolidate_check.csv'))}
    cost=[];raw=[];items=[];measures=None
    arms=(*CROSS,*TIME)
    for s in SEEDS:
        base=dict(model=m,seed=s)
        data={};saved={}
        warm,_,_=original.verify(m,s,'warm',old)
        original_items={(v['style'],v['rule'],v['i']):v for v in warm}
        for k in arms:
            assert source[s,k]['sha']==fp(edited(s,k))
            if k in BASE:
                assert old[s,BASE[k]]['sha']==source[s,k]['sha']
                rows,words,c=original.verify(m,s,BASE[k],old)
                c['method']=k
            else:rows,words,c=verify(m,s,k,source)
            saved[k]=c
            cost.append(c)
            f=dict(**base,method=k)
            for r,y,z in zip(tests(s),references(s,k),words,strict=True):
                raw.append(dict(**f,i=r['i'],view=r['view'],style=r['style'],slot=r['slot'],output=z,truth=y,correct=int(norm(z)==norm(y))))
            for v in rows:
                initial=original_items[v['style'],v['rule'],v['i']]
                v['old_ok_new_fail']=initial['D']*initial['A']*initial['replay']*initial['E']*v['basic_fail']
                if measures is None:measures=[e for e in v if e not in ('i','style','category','rule','slot')]
                items.append(dict(**f,**v))
            print('verified',s,k,flush=True)
        assert len({saved[k]['target_tokens']for k in saved})==1
        h={saved[k]['train']-int(source[s,k]['current'])-int(source[s,k]['archive'])for k in saved}
        assert len(h)==1
    cols=['model','method','style','rule']
    for name,a in [('outputs',raw),('items',items),('cost',cost)]:save(dest/(name+'.csv'),a)
    for name,by in [('relation',['category']),('position',['slot']),('rates',[])]:
        cases=list(grouped(items,cols+by+['seed'],measures))
        avg=list(grouped(cases,cols+by,measures,True))
        save(dest/(name+'.csv'),cases);save(dest/(name+'_means.csv'),avg)
    for r in avg:
        if r['style']=='familiar'and r['rule']=='direct':
            print(r['method'],*(round(100*r[h],1)for h in ('D','A','replay','E','F','R','J','both_assignments','basic_fail','old_ok_new_fail')))
    deltas=[]
    for s,style,rule in product(SEEDS,STYLES,('direct','resolver')):
        q=dict(model=m,seed=s,style=style,rule=rule)
        z={r['method']:r for r in cases if all(r[t]==v for t,v in q.items())}
        assert len(z)==len(arms)
        for arm in arms:
            for b in arms:
                if arm==b:continue
                delta={h:z[arm][h]-z[b][h] for h in measures}
                deltas.append(dict(**q,method=arm,base=b,**delta))
        for arm in CROSS:
            if 'U'in arm:continue
            p=arm[0]+'U';v='U'+arm[1]
            delta={h:z[arm][h]-z[p][h]-z[v][h]+z['UU'][h] for h in measures}
            deltas.append(dict(**q,method=arm,base=p+'+'+v+'-UU',**delta))
    save(dest/'paired.csv',deltas)
    save(dest/'effect.csv',list(grouped(deltas,cols+['base'],measures,True)))
    print('checked',len(cost),'histories',len(raw),'answers',sum(z['truncated']for z in cost),'truncated')
if __name__=='__main__':collect()
