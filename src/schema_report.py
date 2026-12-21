"""Reconstruct the actual experiments and evaluate cold weights independently of the acquisition process."""
from schema_stream import (ROOT,OUT,MODES,TRIALS,load,sha,read,public,htxt,draw,pool,interact,
        specfile,episode,actual,policy,softmax,scores,dumpcsv)
from schema_pair import unique_eval,tie,location
from collections import defaultdict
import numpy as np,csv,json,hashlib,sys
def histories(d):
    if (d/'complete.json').is_file():
        return load(d/'complete.json')['history']
    # One slow machine in study 239. Read only fully finished independent arms.
    # No synthesis of a completion flag. Require exact agreement with the
    # replacement's archived inputs as well as independent environment replay.
    assert d.name=='schema239_olmo7_241_cycle_7792196'
    assert load(d/'args.json')==dict(model='olmo7',seed=241,modes=['cycle','reverse','uniform'])
    h=load(d/'progress.json')
    assert list(h)==['cycle','reverse']and all(len(x)==3 for x in h.values())
    other=d.with_name('schema239_olmo7_241_uniform_7792537')
    first=load(d/'hashes.json')
    second=load(other/'hashes.json')
    # The only change was in the uncalled SQL capture helper used in study 242.
    # The training path imports only OUT, docwrite and htxt from schema_load.
    if first!=second:
        assert first.pop('schema_load.py')=='e21d1bc0ae9063d46ece38bcc3f0b6238979ac44516f4344ac1e0ca6033b22d0'
        assert second.pop('schema_load.py')=='db46b21ef0b3415fb427170d1c7d22e2903496435c1c442bc1b24a1c251068a6'
        assert first==second
        import ast
        def rest(folder):
            tree=ast.parse((folder/'code/schema_load.py').read_text())
            tree.body=[node for node in tree.body if getattr(node,'name','')!='capture']
            return ast.dump(tree)
        assert rest(d)==rest(other)
    return h
def paths(m,s):
    out={}
    sources=set()
    for d in (ROOT/'runs').glob(f'schema239_{m}_{s}_*'):
        f=d/'complete.json'
        if f.is_file():
            c=load(f)
            assert c['model']==m and c['seed']==s
            assert all(sha(OUT/k)==v for k,v in c['source'].items())
            sources.add(json.dumps(c['source'],sort_keys=True))
        elif d.name!='schema239_olmo7_241_cycle_7792196':continue
        assert all(sha(d/'code'/k)==v for k,v in load(d/'hashes.json').items())
        assert sha(specfile(s))==sha(d/'code'/specfile(s).name)
        for a,v in histories(d).items():
            assert a not in out and len(v)==3
            assert all(x['model']==m and x['seed']==s for x in v)
            out[a]=d
    assert len(sources)==1 and set(out)==set(MODES),out
    return out
def saved(d,a,j,full=True):
    f=d/a/str(j)
    h=load(f/'record.json')
    assert all(sha(f/k)==v for k,v in h['hashes'].items() if full or not k.startswith('adapter/'))
    assert h['phase']==j and h['collector']==a and h['counts']['steps']==24*j
    assert np.isfinite(np.load(f/'train.npy')).all()
    x=dict(np.load(f/'values.npz'))
    assert all(v.ndim==2 and np.isfinite(v).all()for v in x.values())
    return x,h,load(f/'observed.json')
def verify_phase(z,z0,x,cat,s,a,records,h,examples,j,prev):
    assert len(examples)==len(records)==h['visits']
    for obj,r in zip(examples,records):
        db=r['db']
        frozen=z0 if a=='frozen'else z
        rep=episode(x[db],cat[db]['fields'],r,frozen[db],a,s)
        assert rep==obj,(s,a,j,db,rep['order'],obj['order'])
        if a!='greedy':assert len(obj['trace'])==r['rank']
    prompts=hashlib.sha256();grants=hashlib.sha256()
    for win,mask,v in draw(pool(prev+examples),s,j-1):
        prompts.update(json.dumps(win).encode())
        grants.update(v.tobytes())
    assert h['prompts']==prompts.hexdigest()and h['observation']==grants.hexdigest()
def details(zid,p0,p1,p2,y,g,h,ep,seed):
    # No memory is available to any of the three parameter-only readouts.
    loc0,loc=y[g].argmax(),y[h].argmax()
    assert y[g].sum()==y[h].sum()==1
    visits=[x[0]for x in ep['trace']]
    found=loc in visits
    ask=ep['requests'][1]
    assert found==any(ask in names for _,names in ep['trace'])and visits[-1]==loc0
    unknown=sorted(set(range(y.shape[1]))-set(visits))
    assert found or loc in unknown
    q=softmax(p0[h])
    allowed=[loc]if found else unknown
    b=q[allowed];b=b/b.sum()
    perm=tie(zid,len(q),seed)
    ranks=np.argsort(perm)
    pick=lambda p,ok:min(ok,key=lambda k:(-p[k],ranks[k]))
    memory=pick(q,allowed)==loc
    info=dict(n=len(q),calls=len(visits),same=int(loc0==loc),found=int(found),inferred=int(len(allowed)==1),
              one_guess=int(memory),posterior_entropy=float(-np.sum(b*np.log(b))),
              surprise=float(-np.log(q[allowed].sum())))
    for k,z in [('before',p0),('after',p1),('final',p2)]:
        for lab,r,truth in [('',h,loc),('main_',g,loc0)]:
            arr=softmax(z[r])
            name=lab+k
            info[name]=int(pick(arr,perm)==truth)
            info[name+'_loss']=float(-np.log(arr[truth]))
            info[name+'_rr']=1./(1+int((arr>arr[truth]).sum())+int(((arr==arr[truth])&(ranks<ranks[truth])).sum()))
    info['post_guess']=int(pick(p1[h],allowed)==loc)
    return info
def heldout(m,s,a,j,db,x,cat,z):
    y=actual(x[db],cat[db])
    rec=next(unique_eval(z[db],y,db))
    singles=y.sum(1)==1
    p=softmax(z[db][singles])
    nll=-np.mean(np.log(p[y[singles]]))
    return dict(model=m,seed=s,mode=a,phase=j,db=db,goals=rec['goals'],n=rec['n'],loss=nll,
        **{k:rec[k]for k in ['first','greedy_cost','plus','minus','gain','greedy','uniform','gain_one','plus_one','predicted_gap']})
def evaluate(m,s):
    folders=paths(m,s)
    req=read('fields');cat=read('catalog');initial=scores(m)
    spec=load(specfile(s))
    fresh=[];adapt=[];budget=[]
    for db in spec['hold']:fresh.append(heldout(m,s,'base',0,db,req,cat,initial))
    for a,d in folders.items():
        checkpoints=[initial]
        logs=[]
        prev=[]
        for j,source in enumerate(spec['rounds'],1):
            z,h,examples=saved(d,a,j)
            assert h==histories(d)[a][j-1]
            verify_phase(checkpoints[-1],initial,req,cat,s,a,source,h,examples,j,prev)
            prev.extend(examples);logs.append(examples);checkpoints.append(z)
            for db in spec['hold']:fresh.append(heldout(m,s,a,j,db,req,cat,z))
            budget.append(dict(model=m,seed=s,mode=a,phase=j,n=h['visits'],calls=h['calls'],matches=h['matches'],
                          prompt=h['prompts'],seconds=h['elapsed'],**h['counts']))
        for j,(source,examples)in enumerate(zip(spec['rounds'],logs),1):
            for r,ep in zip(source,examples):
                db=r['db']
                y=actual(req[db],cat[db])
                adapt.append(dict(model=m,seed=s,mode=a,phase=j,db=db,g=r['g'],h=r['h'],
                    **details(db,checkpoints[j-1][db],checkpoints[j][db],checkpoints[-1][db],y,r['g'],r['h'],ep,s)))
        print('closed',m,s,a,len(adapt),len(fresh),flush=True)
    for j in range(1,4):
        rows=[r for r in budget if r['phase']==j]
        assert len(set(x['calls'] for x in rows if x['mode']!='greedy'))==1
        assert len(set((x['prompt'],x['train'],x['train_padded']) for x in rows))==1
    for key,y in [('exposed',adapt),('transfer',fresh),('budget',budget)]:
        dumpcsv(OUT/f'learn239_{m}_{s}_{key}.csv',y)
    print('verified',m,s)
def combine(m,kind):
    text=[]
    for s in TRIALS:
        with open(OUT/f'learn239_{m}_{s}_{kind}.csv')as f:text.extend(csv.DictReader(f))
    ignore={'db','seed','mode','model','phase','g','h','goals'}
    keys=[k for k in text[0]if k not in ignore]
    cluster=defaultdict(list)
    for row in text:
        a=row['mode']
        j=int(row['phase'])
        if kind=='exposed':
            variants=['all','round'+str(j),'n3'if int(row['n'])==3 else 'n4+']
        else:variants=['round'+str(j)]
        for t in variants:cluster[t,a,row['db']].append([float(row[k])for k in keys])
    dd=defaultdict(dict)
    rows=[];contrasts=[]
    for (t,a,db),v in cluster.items():dd[t,a][db]=np.mean(v,0)
    for (t,a),unit in dd.items():
        ids=sorted(unit)
        x=np.stack([unit[d]for d in ids])
        base=dict(model=m,scope=t,mode=a,units=len(x))
        rows.append(dict(**base,**dict(zip(keys,x.mean(0)))))
        if t==('all'if kind=='exposed'else 'round3')or a=='base':
            show=['calls','found','inferred','one_guess','before','after','final','before_loss','after_loss','final_loss']if kind=='exposed'else ['first','loss','greedy_cost','uniform','plus','minus']
            print(kind,t,a,len(x),' '.join(f"{q}={rows[-1][q]:.4f}"for q in show))
        if a=='base':continue
        for ref in [*MODES]+(['base']if kind=='transfer'else []):
            if ref==a:continue
            v=dd['round0'if ref=='base'else t,ref]
            assert set(ids)==set(v)
            y=np.stack([v[d]for d in ids]);delta=x-y
            rng=np.random.default_rng(239)
            w=rng.multinomial(len(x),np.ones(len(x))/len(x),size=5000)
            intervals=np.quantile(w@delta/len(x),[.025,.975],axis=0)
            means=delta.mean(0)
            for i,k in enumerate(keys):contrasts.append(dict(**base,ref=ref,metric=k,delta=means[i],
                    lo=intervals[0,i],hi=intervals[1,i]))
    dumpcsv(OUT/f'learn239_{m}_{kind}_summary.csv',rows)
    dumpcsv(OUT/f'learn239_{m}_{kind}_contrasts.csv',contrasts)
if __name__=='__main__':
    if len(sys.argv)==3:evaluate(sys.argv[1],int(sys.argv[2]))
    else:
        for v in ['exposed','transfer']:combine(sys.argv[1],v)
