"""Reconstruct SGD cache histories and evaluate all subsequent tool states."""
from cl_hits import *
from cl_delta_report import DEST,save,grouped
from functools import lru_cache
import csv,argparse
WORLDS=range(5)
STYLES=('main','reverse')
def load(f):return json.loads(f.read_text())
def folder(m,s,k):
    v,=ROOT.glob(f'runs/hits_{m}_{s}_{k}_*/complete.json')
    return v.parent
def verify(m,s,k):
    p=folder(m,s,k);d=load(p/'complete.json')
    assert (m,s,k)==(d['model'],d['seed'],d['method'])
    assert d['order']==list(order(s)) and d['source']==HASH
    assert d['population']==fp(db()) and d['partition']==fp(partition(s))
    hashes=load(p/'hashes.json')
    assert all(sha(p/'code'/a)==b for a,b in hashes.items())
    assert sha(p/'adapter/adapter_model.safetensors')==d['adapter']
    assert sha(p/'curve.npy')==d['curve']
    c=np.load(p/'curve.npy',allow_pickle=False)
    assert c.shape==(W if k==WARM else N*3,2)and np.isfinite(c).all()
    assert len(c)==d['counts']['steps']
    if k!=WARM:
        prior=folder(m,s,WARM)
        assert d['parent']==prior.name and d['parent_hash']==sha(prior/'complete.json')
        assert hashes==load(prior/'hashes.json')
        assert d['reload']<.2
        assert sha(p/'log.json')==d['logs']
    for i,q in enumerate(d['tests']):assert q['fp']==fp(questions(i))
    assert d['counts']['train']==sum(v['tokens']for v in d['train'].values())
    stages=('-1',)if k==WARM else ('pre','0','1','2')
    assert set(d['eval'])==set(stages)
    z=[]
    for h in stages:
        path=p/('stage'+h+'.npy')
        assert sha(path)==d['eval'][h]['sha']
        v=np.load(path,allow_pickle=False)
        assert np.isfinite(v).all() and v.shape==(2,len(db()),5,2)
        z.append(v)
    state={};actions=[];bad=0;examples=0
    for h in ([-1] if k==WARM else range(3)):
        if h>=0:state.update(intake(s,h,k,z[h][0]))
        rows=stream(s,h,k,state)
        assert fp(rows)==d['train'][str(h)]['fp']
        assert len(rows)==d['train'][str(h)]['rows']
        if h>=0:
            def wrong(t):
                q,y,i,m,w=t
                b,=[v for v in BOARDS if text(i,v)==q]
                return int(supervise(i,b)!=y)
            sel=[r for r in rows if r[3]!='A']
            bad+=sum(map(wrong,sel));examples+=len(sel)
            for i,hit,replay,*_ in schedule(s,h):
                actions.append((i,state[i]['y']))
                assert admitted(i,state[i]['y'])
    if k!=WARM:
        assert state=={int(j):a for j,a in load(p/'log.json').items()}
        assert len(actions)==3456 and len(state)==244 and len({i for i,y in actions})==244
        assert np.max(abs(z[0]-np.load(prior/'stage-1.npy')))==d['reload']
    expense=dict(model=m,seed=s,method=k,job=p.name,total=d['total_s'],train_s=sum(x['seconds']for x in d['train'].values()),
          eval_s=sum(x['seconds']for x in d['eval'].values()),peak_mib=d['peak_mib'],reload=d.get('reload',0.),
          prompts=examples,invalid=bad,interactions=len(actions),tool_queries=len(state),retries=sum(1-b['first']for b in state.values()),
          extra=sum(b['calls']for b in state.values()),served=fp(actions),**d['counts'])
    return z,state,expense

@lru_cache(None)
def lexical(s):
    # A-only field supervision, one text classifier per service. No learned B labels.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    pred={}
    for service in SERVICES:
        pool=ids(s,'A',(service,));test=ids(s,'B',(service,))
        def x(i):return norm(db()[i]['q'])
        v=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),lowercase=True)
        tr=v.fit_transform(list(map(x,pool)));te=v.transform(list(map(x,test)))
        y=[db()[i]['truth']for i in pool]
        assert len(set(y))==2
        m=LogisticRegression(C=10.,max_iter=300,class_weight='balanced').fit(tr,y)
        for i,w in zip(test,m.predict(te)):pred[i]=int(w)
    return pred
def read(i,z):
    return z[i].argmax(-1).astype(int)
def field_action(j):
    return np.array([v[j]for v in BOARDS[1:]],dtype=int)
def score(i,p):
    b=db()[i]['observed'];target=db()[i]['truth'];y=b[target]
    expected=np.array([y,*field_action(target)])
    correct=(p==expected)
    same=BOARDS.index(b)
    def index(k):
        q=list(b);q[k]^=1
        return BOARDS.index(tuple(q))
    e=index(target);u=index(1-target);t=BOARDS.index(tuple(1-x for x in b))
    assert sorted([same,e,u,t])==[1,2,3,4]
    f=correct[1:].all()
    r=dict(D=correct[0],P=correct[same],E=correct[e],U=correct[u],T=correct[t],
           X=correct[2] and correct[3],F=f,J=correct.all(),agreement=correct[same]and correct[u],
           change=correct[e]and correct[t],stale_both=p[e]==y and p[t]==y,
           all_default=(p[1:]==y).all(),all_wrong=(p[1:]!=expected[1:]).all(),
           copied_other=(p[1:]==field_action(1-target)).all(),forecast=(p[e]!=p[same]and p[u]==p[same]),
           both_now=correct[0]and correct[same],miss=correct[0]and correct[same]and not correct[e])
    return {k:int(v)for k,v in r.items()}
def estimate(z,coin):
    # Column 0 is the only positive field in assignment 10, column 1 in 01.
    a=z[2:4,1].astype(float)-z[2:4,0]
    return coin if a[0]==a[1] else int(a[0]>a[1])
def systems(i,s,z,pre,warm,state):
    direct=read(i,z);fallback=direct[0:1]
    y=state[i]['y'];possible=state[i]['options']
    b=db()[i]['observed']
    assert b[db()[i]['truth']]==y
    coin=roll('cache tie',s,i).randrange(2)
    use=possible[0]if len(possible)==1 else coin
    yield 'direct',direct
    yield 'literal',np.r_[fallback,[y]*4]
    yield 'warm',np.r_[fallback,read(i,warm)[1:]]
    yield 'before',np.r_[fallback,read(i,pre)[1:]]
    for key,j in [('random',use),('lex',lexical(s)[i]),('oldprobe',estimate(pre[i],coin)),('nowprobe',estimate(z[i],coin))]:
        yield key,np.r_[fallback,field_action(possible[0]if len(possible)==1 else j)]
    yield 'lexall',np.r_[fallback,field_action(lexical(s)[i])]
    for key,uncertain in [('projection',direct),('prior_projection',read(i,warm))]:
        q=direct.copy()
        for n,v in enumerate(BOARDS[1:],1):
            vals={v[h]for h in possible}
            q[n]=next(iter(vals))if len(vals)==1 else uncertain[n]
        yield key,q
    yield 'truth',np.r_[fallback,field_action(db()[i]['truth'])]

@lru_cache(None)
def attributes(s,i):
    v=db()[i]
    return dict(i=i,domain=v['domain'],episode=order(s).index(v['domain']),ambiguous=int(len(set(v['observed']))==1),
        repeat=int(norm(v['q'])in {norm(db()[j]['q'])for j in ids(s,'A')}),y=v['y'],target=v['truth'])
def item(v,baseline):
    return {**v,'lost':baseline['F']*(1-v['F']),'gained':(1-baseline['F'])*v['F'],
        'succeeded_then_missed':baseline['F']*v['miss'],'all_prior':baseline['F']*v['both_now']}
def aggregate(dest,name,rows,columns,measures,other=()):
    group=columns+list(other)
    bydomain=list(grouped(rows,group+['seed','domain'],measures))
    bysplit=list(grouped(bydomain,group+['seed'],measures))
    avg=list(grouped(bysplit,group,measures,True))
    save(dest/(name+'.csv'),bysplit);save(dest/(name+'_means.csv'),avg)
    if not other:save(dest/(name+'_domains.csv'),bydomain)
    return bysplit,avg
def collect(m='olmo1',warm_only=False):
    dest=DEST/('hits_'+m+('_warm' if warm_only else ''))
    rows=[];results=[];cost=[];paths=[];keys=list(score(0,np.zeros(5,int)))
    final=keys+['lost','gained','succeeded_then_missed','all_prior']
    for s in SEEDS:
        initial,_,c=verify(m,s,WARM)
        initial=initial[0];cost.append(c)
        served=None
        for k in ((WARM,)if warm_only else (WARM,*ARMS)):
            if k!=WARM:
                zg,history,c=verify(m,s,k);cost.append(c)
                if served is None:served=c['served']
                assert served==c['served']
            else:zg=[initial];history={}
            for style,st in enumerate(STYLES):
                common=dict(seed=s,model=m,method=k,style=st)
                x=[z[style]for z in zg]
                for cohort in 'ABC':
                    for i in ids(s,cohort):
                        meta=attributes(s,i)
                        line=dict(**common,**meta,cohort=cohort)
                        for h,z in enumerate(x):
                            obs=score(i,read(i,z))
                            rows.append(dict(**line,stage=h-1,**obs))
                        if cohort!='B' or k==WARM:continue
                        current=x[-1];prior=x[meta['episode']]
                        before=score(i,read(i,prior))
                        after=score(i,read(i,x[meta['episode']+1]))
                        for name,p in systems(i,s,current,prior,initial[style],history):
                            out=score(i,p)
                            results.append(dict(**line,system=name,first=history[i]['first'],**item(out,before)))
                        paths.append(dict(**line,first=history[i]['first'],
                            **{z+'_'+b:o[b] for z,o in [('pre',before),('post',after),('last',obs)]for b in keys}))
            print('verified',s,k,flush=True)
    cols=['model','method','style']
    save(dest/'cost.csv',cost)
    save(dest/'stages.csv',rows)
    _,hist=aggregate(dest,'history',rows,cols+['stage','cohort'],keys)
    for r in hist:
        if r['method']==WARM and r['style']=='main':print('warm',r['cohort'],*(round(100*r[f],1)for f in ('D','P','E','U','T','X','F','J')))
    if warm_only:return
    save(dest/'paths.csv',paths)
    save(dest/'items.csv',results)
    pathkeys=[k+'_'+t for k in ('pre','post','last')for t in keys]
    _,pa=aggregate(dest,'progress',paths,cols,pathkeys)
    cols=cols+['system']
    split,avg=aggregate(dest,'rates',results,cols,final)
    for field in ['ambiguous','first','repeat','y']:
        aggregate(dest,field,results,cols,final,(field,))
    paired=[]
    for v in split:
        for w in split:
            if (v['seed'],v['style'])!=(w['seed'],w['style']) or w['system']!='direct':continue
            if v['system']!='direct'and v['method']!=w['method']:continue
            paired.append(dict(**{k:v[k]for k in cols+['seed']},base=w['method'],**{k:v[k]-w[k]for k in final}))
    save(dest/'paired.csv',paired)
    save(dest/'effects.csv',list(grouped(paired,cols+['base'],final,True)))
    for r in avg:
        if r['style']!='main' or (r['method']!='hit' and r['system']!='direct'):continue
        u,=[v for v in pa if v['method']==r['method']and v['style']=='main']
        print(r['method'],r['system'],*(round(100*u[q+'_F'],1)for q in ('pre','post')),
              *(round(100*r[f],1)for f in ('D','P','E','U','T','X','F','J','succeeded_then_missed')))
    print('verified',len(cost),'histories',len(paths),'paths')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='olmo1');p.add_argument('--warm',action='store_true')
    a=p.parse_args()
    collect(a.model,a.warm)
