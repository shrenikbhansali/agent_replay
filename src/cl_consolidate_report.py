"""Verify raw multi-token outputs, old/new obligations and paired recovery by subject."""
from cl_consolidate_score import *
from cl_delta_report import save,grouped,DEST
from cl_address import load
from itertools import product
import csv,argparse

def directories(m,s,k):
    f,=ROOT.glob(f'runs/consolidate_{m}_{s}_{k}_*/complete.json')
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
        assert load(path/'hashes.json')==load(parent/'hashes.json')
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
def exposure(s):
    old=episodes(s)
    count=Counter()
    for i in schedule(s)[1]:
        current,_,_=identify(old[i])
        count.update(current.keys())
    assert sum(count.values())==N//8*K
    return {x['i']:count[subject_q(x)]for x in records().values()}
def collect(m='olmo1',seeds=SEEDS,arms=('warm',*ARMS),label=''):
    assert arms[0]=='warm'
    dest=DEST/('consolidate_'+m+label)
    source={(int(x['seed']),x['method']):x for x in csv.DictReader(open(DEST/'consolidate_check.csv'))}
    cost=[];raw=[];items=[];deltas=[];counts=[];keys=None
    for s in seeds:
        base=dict(model=m,seed=s)
        data={};saved={}
        number=exposure(s)
        for k in arms:
            rows,words,c=verify(m,s,k,source)
            saved[k]=c
            cost.append(c)
            f=dict(**base,method=k)
            for r,y,z in zip(tests(s),references(s,k),words,strict=True):
                raw.append(dict(**f,i=r['i'],view=r['view'],style=r['style'],slot=r['slot'],output=z,truth=y,correct=int(norm(z)==norm(y))))
            if keys is None:keys=[v for v in rows[0]if v not in ('i','style','category','rule','slot')]
            for row in rows:
                item=dict(**f,**row,n_few=number[row['i']])
                key=(item['style'],item['rule'],item['i'])
                if k=='warm':
                    data[key]={}
                else:
                    assert key in data and k not in data[key]
                initial=item if k=='warm'else data[key]['warm']
                # The replay test and the unseen future correction have identical labels at both stages.
                item.update(
                    passed_then_lost=initial['E']*(1-item['E']),
                    failed_then_gained=(1-initial['E'])*item['E'],
                    replay_held=initial['replay']*item['replay'],
                    adapted_but_lost=initial['E']*item['basic_fail'],
                    all_old_held_but_lost=initial['D']*initial['A']*initial['replay']*initial['E']*item['basic_fail'],
                    kept_old_F_not_E=initial['F']*item['basic_fail'],
                    correct_both_defaults=initial['D']*item['D'],
                    archive_held=initial['A']*item['A'])
                data[key][k]=item;items.append(item)
        if 'literal'in saved:
            for k in ('swap','order','few','fixed'):
                if k not in saved:continue
                for h in ('train','target_tokens'):
                    assert saved[k][h]==saved['literal'][h],(s,k,h)
        measures=keys+['passed_then_lost','failed_then_gained','replay_held','adapted_but_lost','all_old_held_but_lost',
                            'kept_old_F_not_E','correct_both_defaults','archive_held']
        for style,rule in product(STYLES,('direct','resolver')):
            q=dict(**base,style=style,rule=rule)
            z=[v for (h,w,i),v in data.items()if(h,w)==(style,rule)]
            assert len(z)==256
            for arm in arms:
                n=sum(v[arm]['basic']for v in z)
                counts.append(dict(**q,method=arm,total=len(z),basic=n,fail=sum(v[arm]['basic_fail']for v in z),
                            lost=sum(v[arm]['adapted_but_lost']for v in z),
                            before=sum(v[arm]['passed_then_lost']for v in z),after=sum(v[arm]['failed_then_gained']for v in z)))
                if arm=='warm':continue
                for b in arms:
                    if arm==b or (b not in ('literal','warm')and arm!='swap'):continue
                    x=np.array([[v[arm][h]-v[b][h]for h in measures]for v in z])
                    # Post-treatment conditioning is descriptive only.
                    for cut,j in [('all',np.ones(len(z),bool)),('both_basic',np.array([v[arm]['basic']*v[b]['basic']for v in z],bool))]:
                        if not j.any():continue
                        p=dict(**q,method=arm,base=b,subset=cut,n=int(j.sum()))
                        for h,w in zip(measures,x[j].T):
                            p[h]=w.mean();p[h+'_wins']=int((w>0).sum());p[h+'_losses']=int((w<0).sum())
                        deltas.append(p)
    cols=['model','method','style','rule']
    for name,a in [('outputs',raw),('items',items),('cost',cost),('loss',counts)]:
        save(dest/(name+'.csv'),a)
    if deltas:
        save(dest/'paired.csv',deltas)
        save(dest/'effect.csv',list(grouped(deltas,cols+['base','subset'],['n',*measures],True)))
    for name,by in [('rates',[]),('relation',['category']),('position',['slot']),('exposure',['n_few'])]:
        cases=list(grouped(items,cols+by+['seed'],measures))
        avg=list(grouped(cases,cols+by,measures,True))
        save(dest/(name+'.csv'),cases);save(dest/(name+'_means.csv'),avg)
        if name=='rates':
            for r in avg:
                if r['style']=='familiar' and r['rule']=='direct':
                    print(r['method'],*(round(100*r[h],1)for h in ('D','A','replay','E','F','R','J','both_assignments','basic_fail','adapted_but_lost')))
    print('verified',len(cost),'histories',len(raw),'answers',sum(z['truncated'] for z in cost),'truncated')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('--warm',action='store_true');p.add_argument('--first',action='store_true')
    a=p.parse_args()
    if a.warm:collect(a.model,SEEDS,('warm',),'_warm')
    elif a.first:collect(a.model,SEEDS,('warm','literal','swap'),'_first')
    else:collect(a.model)
