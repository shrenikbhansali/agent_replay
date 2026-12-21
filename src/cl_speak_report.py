"""Compare joint linkage using actual replies, hard likelihood decisions and graded observations."""
from cl_visit_eval import *
from cl_speak import docket,identity,outputs,SETUP,METHODS,PHASES
from scipy.special import softmax
from scipy.stats import rankdata
import itertools
HARD=['hard','field','override','legal','legal_field','calibrated','calibrated_field','borda']
GRADED=['probability','length','one','log']
RULES=HARD+GRADED
def audit(m,s):
    src=outputs(m,s);d=loads(src/'complete.json');calls=docket(s)
    assert (m,s)==(d['model'],d['seed'])and d['proof']==sha(SETUP)
    assert d['inputs']==identity(s,calls)==loads(SETUP)[str(s)]
    assert all(sha(src/'code'/f)==v for f,v in loads(src/'hashes.json').items())
    assert set(d['history'])=={k+str(h)for k,h in product(PHASES,(0,1))}
    return calls,src,d
def readout(m,s,h,k,src,d,task,pub):
    piece=k+str(h)
    data=d['history'][piece];state=folder(m,s,h,k)
    assert data['parent']==state.name and data['parent_sha']==sha(state/'complete.json')
    assert data['adapter']==sha(state/'adapter/adapter_model.safetensors')
    file=src/(piece+'.json');assert sha(file)==data['output']
    out=loads(file);eos=d['eos']
    gen=data['cost']
    assert gen['rows']==len(out['words'])==len(out['ids'])==len(task)
    cut=[eos not in x for x in out['ids']]
    assert all(0<len(v)<=56 and (not c or len(v)==56)for v,c in zip(out['ids'],cut))
    assert sum(cut)==gen['truncated']
    assert sum(len(row)if j else row.index(eos)+1 for j,row in zip(cut,out['ids']))==gen['generated']
    assert data['counts']['train']==data['counts']['steps']==0
    assert data['counts']['eval']==gen['generated']+gen['input']-gen['rows']
    schema=pub['schema']
    good=[];answers=[];names=pub['names']
    for q,raw,c in zip(task,out['words'],cut):
        assert q['name']==names[q['user']]
        p=None if c else execute(q,schema,raw)
        ok=p is not None and all(p['arguments'][key]==v for key,v in q['override'].items())
        answers.append(p['arguments']if ok else None)
        good.append(int(ok))
    cost=dict(rows=gen['rows'],generated=gen['generated'],tokens=gen['input'],valid=np.mean(good[:320]),
               respected=np.mean(good[320:]),seconds=data['seconds'],truncated=gen['truncated'])
    # Same prompts other than names. A response identity includes all text to the first EOS.
    def features(pos):
        return [tuple(tuple(msg[:msg.index(eos)+1])if eos in msg else tuple(msg)
              for j,msg in enumerate(out['ids'])if pos(j)and task[j]['user']==u)for u in range(B)]
    probes={'one':features(lambda j:j<320 and (j//20)%4==0),'four':features(lambda j:j<320),
            'extended':features(lambda j:True)}
    assert all(len(e)==4 for e in probes['one'])and all(len(e)==16 for e in probes['four'])
    assert all(len(e)==80 for e in probes['extended'])
    return cost,answers,probes

def hard_probes(pub,task,answers):
    # Indexing by canonical public profiles rather than caller labels.
    bank=pub['roster']
    d={a:np.zeros((B,B),np.int64)for a in ('hard','field','override')}
    count=Counter()
    for q in task:
        k=q['tool']
        for v in pub['schema'][k]['fields'][1:]:
            if v not in q['override']:count[q['user'],k,v]+=1
    for q,p in zip(task,answers):
        if p is None:continue
        i=q['user'];k=q['tool'];keys=pub['schema'][k]['fields'][1:]
        for j,row in enumerate(bank):
            hits=[p[u]==v for u,v in zip(keys,row[k])]
            if not q['override']:
                d['hard'][i,j]+=int(all(hits))
                d['field'][i,j]+=sum(hits)*(2//len(keys))
            for key,match in zip(keys,hits):
                if key in q['override']:continue
                div=len(keys)*count[i,k,key]
                assert 96%div==0
                if match:d['override'][i,j]+=96//div
    assert d['hard'].max()<=16 and d['field'].max()<=32 and d['override'].max()<=384
    return d

def scoring(pub,obs):
    names=pub['names'];ix=pub['index']
    methods={k:np.zeros((B,B))for k in RULES if k not in ('hard','field','override')}
    features={k:[[]for _ in names]for k in ['legal','calibrated']}
    for a,t in enumerate(BASE):
        g=np.array(pub['grid'][a]);n=len(g)
        prob=[[v for v in obs if v['service']==t and v['customer']==name]for name in names]
        x=np.array([[f['logp']for f in series]for series in prob])
        y=np.array([[f['length']for f in series]for series in prob])
        assert x.shape==y.shape==(B,4,n)
        j=ix[:,a]
        for name,data in [('legal',x),('calibrated',x-x.mean(0,keepdims=True))]:
            win=data.argmax(-1)
            for i,v in enumerate(win):features[name][i].extend(v.tolist())
            methods[name]+=(win[:,:,None]==j).sum(1)
            slots=(g[win][:,:,None,:]==g[j][None,None,:,:]).sum((1,3))
            methods[name+'_field']+=slots*(2//g.shape[1])
        methods['borda']+=2*rankdata(x,method='average',axis=-1).sum(1)[:,j]
        methods['probability']+=softmax(x,axis=2).mean(1)[:,j]
        methods['length']+=(x/y).mean(1)[:,j]
        methods['one']+=x[:,0,j]
        methods['log']+=x.mean(1)[:,j]
    for k,x in methods.items():
        assert np.isfinite(x).all()
        if k in HARD:assert np.all(x==np.rint(x))
    return methods,{k:[tuple(v)for v in f]for k,f in features.items()}

def observation_bound(pub,obs,actual):
    # An oracle knows the joint empirical law of (observed outcome pattern, true template).
    # Resolution of the templates, not necessarily of the underlying example identities.
    groups=defaultdict(list)
    for i,word in enumerate(obs):groups[word].append(pub['equiv'][actual[i]])
    exact=sum(max(Counter(g).values())for g in groups.values())
    same=sum(len(v) for v in groups.values()if len(v)>1)
    return dict(unique=len(groups),repeated=same,oracle=exact/B)
def matched(pub,seq,w):
    users,_,t,masks=seq
    raw=by_cycles(w)
    d=replan(w,users,masks)
    point,picks=linked(pub,seq,rating=d)
    base,_=linked(pub,seq,rating=raw[users],frozen=True)
    # The stored ranking uses a canonical tie break for the current caller.
    assert np.all(point['mistakes'][:,0]==base['mistakes'][:,0])
    bound=optimum(w)-w[users[0],t[0]].sum()
    assert np.allclose(point['drop'].sum(1),bound,atol=1e-7,rtol=0)
    return {key:float(np.mean(a))for current,prefix in [(point,''),(base,'fixed_')]
            for k,a in current.items()for key in [prefix+k]if k!='drop'}

def checks():
    for s in SEEDS:
        pub=public(s);task=docket(s);truth=assignment(s,0)
        spec=pub['schema']
        replies=[call(q,spec,pub['roster'][truth[q['user']]][q['tool']])['arguments']for q in task]
        trials=hard_probes(pub,task,replies)
        local=[]
        for q in task[:320]:
            a=BASE.index(q['tool']);num=len(pub['grid'][a]);k=pub['index'][truth[q['user']],a]
            local.append(dict(service=q['tool'],customer=q['name'],logp=[-8*int(j!=k)for j in range(num)],
                   length=[30]*num,menu=q['item']))
        t,_=scoring(pub,local)
        assert np.array_equal(trials['hard'],t['legal'])and np.array_equal(trials['field'],t['legal_field'])
        idx=np.arange(B)
        for k,v in {**trials,**t}.items():
            assert np.all(v[idx,truth]==v.max(1))
            assert np.isclose(optimum(v),v[idx,truth].sum())
    print('verified exact identification on six perfect simulated panels',flush=True)

def collect(m,seeds,label):
    t0=time.monotonic();logs=defaultdict(list)
    dest=PANEL/('responses_'+m+label);dest.mkdir(parents=True,exist_ok=True)
    for s in seeds:
        calls,src,d=audit(m,s)
        pub=public(s)
        for h in (0,1):
            seq=sequences(s,h,pub);truth=assignment(s,h)
            for k in PHASES:
                cost,answers,pats=readout(m,s,h,k,src,d,calls,pub)
                inf=dict(model=m,seed=s,h=h,stage=k)
                logs['cost'].append(dict(**inf,**cost))
                w,_,obs,_=load_score(m,s,h,k,pub)
                scored,variant=scoring(pub,obs)
                assert np.array_equal(scored['log'],w)
                for key,choices in {**pats,**variant}.items():
                    logs['resolution'].append(dict(**inf,signal=key,**observation_bound(pub,choices,truth)))
                matrices={**hard_probes(pub,calls,answers),**scored}
                assert set(matrices)==set(RULES)
                effects={t:matched(pub,seq,matrices[t])for t in RULES}
                for key,z in effects.items():
                    logs['agents'].append(dict(**inf,source=key,**z,
                            over_hard=effects['hard']['mistakes']-z['mistakes'],
                            loss_vs_log=z['mistakes']-effects['log']['mistakes']))
                print('verified',m,s,h,k,round(time.monotonic()-t0,1),flush=True)
    nums=['mistakes','first','flawless','turns','exact','services']
    for prefix,key,g,cols in [('scores','agents',['source'],[*nums,*['fixed_'+n for n in nums],'over_hard','loss_vs_log']),
                              ('capacity','resolution',['signal'],['unique','repeated','oracle']),
                              ('validity','cost',[],['valid','respected','seconds','truncated','tokens','generated'])]:
        columns=['model','stage',*g]
        splits=list(grouped(logs[key],columns+['seed'],cols))
        logs[prefix+'_split']=splits
        logs[prefix+'_mean']=list(grouped(splits,columns,cols,True))
        if key=='agents':
            for r in logs[prefix+'_mean']:
                part=[e for e in splits if all(e[v]==r[v]for v in columns)]
                assert len(part)==len(seeds)
                for q in ('over_hard','loss_vs_log'):
                    r[q+'_positive']=sum(e[q]>1e-9 for e in part)
    for name,records in logs.items():save(dest/(name+'.csv'),records)
    for r in logs['scores_mean']:
        if r['stage']=='shuffle':
            print(r['source'],*(round(r[v],4)for v in ('mistakes','fixed_mistakes','exact','fixed_exact','over_hard','loss_vs_log')))
    meta=dict(runs=[outputs(m,s).name for s in seeds],src={v:sha(ROOT/'src'/v)for v in [
       'cl_speak_report.py','cl_visit.py','cl_visit_eval.py','cl_speak.py','roster_policy.py']},
       files={k:sha(dest/(k+'.csv'))for k in logs})
    (dest/'manifest.json').write_text(json.dumps(meta,indent=2))
    print('verified comparison',len(logs['cost']),len(logs['agents']),flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=(*METHODS,'check'))
    cli.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    cli.add_argument('--label',default='')
    a=cli.parse_args()
    assert a.label or tuple(a.seeds)==SEEDS
    checks()
    if a.model!='check':collect(a.model,a.seeds,a.label)
