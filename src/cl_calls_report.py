"""Verify each checkpoint, score whole actions, join counterfactuals and evaluate executable memories."""
import argparse,csv,itertools
from collections import defaultdict
import numpy as np
from cl_calls import *
from cl_calls_memory import extract,episodes
from cl_delta_report import DEST,save,grouped
from cl_delta import roll
from profile_memory import Memory,combinations_for,METHODS

def audit(m,s,h,k,questions,probes,spec):
    src=folder(m,s,h,k);d=loads(src/'complete.json')
    env=loads(src/'environment.json')
    assert env['target']==('full'if m.endswith('full')else'all')and env['rank']==8
    assert tuple(d[t]for t in ('model','seed','h','stage'))==(m,s,h,k)
    assert all(sha(src/'code'/f)==v for f,v in loads(src/'hashes.json').items())
    assert d['manifest']==sha(PROOF)and d['stream']==sha(pick(s,k,h))
    tok=FOLDER/str(s)/('tokens_'+m.removesuffix('full')+'.json')
    assert d['tokens']==sha(tok) and d['test']==sha(pick(s,'test'))and d['probes']==sha(pick(s,'probes'))
    enc=loads(tok)['training'][k+str(h)if k=='initial'else k]
    t=d['train'];a=d['counts']
    assert t['fp']==fp(fetch(s,k,h))and t['rows']==STEPS*B and t['batches']==a['steps']==STEPS
    assert t['tokens']==a['train']==enc[0]and t['pad']==a['train_padded']==enc[3]and t['scored']==enc[1]
    assert all(d[key]==sha(src/f)for key,f in [('curve','curve.npy'),('adapter','adapter/adapter_model.safetensors'),
             ('scores','scores.npy'),('answers','answers.json')])
    tr=np.load(src/'curve.npy',allow_pickle=False)
    assert tr.shape==(STEPS,2)and np.isfinite(tr).all()
    if k in PRIOR:
        parent=folder(m,s,h,PRIOR[k])
        assert d['parent']==parent.name and d['parent_sha']==sha(parent/'complete.json')
        assert loads(src/'hashes.json')==loads(parent/'hashes.json')
    else:assert 'parent'not in d
    assert d['prompts']==fp([r['prompt']for r in questions])
    answers=loads(src/'answers.json')
    gen=d['generated'];n=gen['rows'];eos=d['eos']
    assert len(answers['words'])==len(answers['ids'])==len(questions)==n==2240
    assert all(0<len(ids)<=56 for ids in answers['ids'])
    cut=[eos not in t for t in answers['ids']]
    assert sum(cut)==gen['truncated']
    assert all(len(ids)==56 for j,ids in enumerate(answers['ids'])if cut[j])
    assert gen['generated']==sum(len(ids)if cut[j]else ids.index(eos)+1 for j,ids in enumerate(answers['ids']))
    q=d['scoring']
    assert q['fp']==fp([(r['prompt'],c)for r in probes for c in candidates(r,spec)])
    extra=a['eval']-q['tokens']-gen['input']-gen['generated']+n
    assert 0<extra<=2*B*t['max_length']
    scores=np.load(src/'scores.npy',allow_pickle=False)
    assert scores.shape==(1920,2)and np.isfinite(scores).all() and scores[:,1].sum()==q['scored']
    cost=dict(model=m,seed=s,h=h,stage=k,run=src.name,seconds=d['seconds'],train_s=d['train_s'],
            probe_s=d['probe_s'],decode_s=d['decode_s'],peak=d['peak_mib'],last_loss=tr[-64:,0].mean(),
            truncated=gen['truncated'],scored=q['scored'],**a)
    return answers['words'],cut,scores,cost

def rates(q,spec,word,truncated,gold):
    parsed=None if truncated else parse(word)
    ans=None if truncated else execute(q,spec,word)
    tool=q['tool'];fields=spec[tool]['fields'][1:];args=gold['arguments']
    public=parsed is not None and parsed['name']==tool and parsed['arguments'].get(q['key'])==q['item']
    match={k:int(ans is not None and ans['arguments'][k]==args[k])for k in fields}
    given=q['override'];aligned=all(match[k]for k in given)
    out=dict(correct=int(ans==gold),exact=int(not truncated and word.strip()==compact(gold)),
            json_ok=int(parsed is not None),public=int(public),valid=int(ans is not None),truncated=int(truncated),
            slot=sum(match.values())/len(fields),override_ok=int(aligned and ans is not None),
            omitted=sum(match[k]for k in fields if k not in given),n_missing=len(fields)-len(given))
    assert not out['exact']or out['correct']
    return ans,out

def point_tests(s,h,record,test,spec,words,cut,programs,labels):
    rules={k:Memory(v)for k,v in programs.items()}
    assert all(len(a.live)==80 for a in rules.values())
    for j,q in enumerate(test):
        cohort=q['cohort'];t=q['tool'];u=q['user']
        if cohort=='primary':expected=labels['initial'][h][u][t]
        elif cohort=='current':expected=labels['second'][u][t]
        else:expected=labels['third'][u][t]
        gold=call(q,spec,expected)
        ans,measured=rates(q,spec,words[j],cut[j],gold)
        obs=dict(**record,idx=j,team=cohort,tool=t,kind=q['kind'],u=u,
                 choice=json.dumps(ans,sort_keys=True,separators=(',',':'))if ans else '',**measured)
        if cohort=='primary':
            args=(q['name'],q['key'],q['item'],q['override'])
            for method,memory in rules.items():
                fixed=memory.patch(ans,*args)
                rendered=memory.draft(*args)
                if q['kind']=='explicit':assert fixed==ans and rendered==gold
                if ans is None:assert fixed is None
                obs[method]=int(fixed==gold)
                obs['render_'+method]=int(rendered==gold)
            obs['stored']=int(obs['valid']and obs['override_ok'])
            assert obs['center']<=obs['stored']and obs['raw']<=obs['stored']
        yield obs

def policies(s,h,record,spec,test,programs,labels,episodes_enabled):
    cases=defaultdict(list)
    for q in test:
        if q['cohort']=='primary':cases[q['name'],q['tool']].append(q)
    assert len(cases)==80
    for (name,k),panel in cases.items():
        u=panel[0]['user'];options=combinations_for(spec[k])
        profile=tuple(labels['initial'][h][u][k])
        y=options.index(profile)
        order={v:r['order'][k][name]for v,r in programs.items()}
        row=dict(**record,tool=k,u=u)
        for method,z in order.items():
            yield 'profiles',dict(**row,method=method,correct=int(z[0]==y),position=z.index(y)+1,
                 reciprocal=1/(z.index(y)+1),n_options=len(options))
        if episodes_enabled:
            rng=roll('198 order',s,u,k)
            ix=np.array([rng.sample(range(16),16) for _ in range(32)])
            perm=np.array([rng.sample(range(len(options)),len(options))for _ in range(32)])
            a=episodes(panel,dict(options=options,fields=spec[k]['fields'][1:],idx=y),order,ix,perm)
            for method,z in a.items():yield 'episodes',dict(**row,method=method,**z)

def make_pairs(panel,stages):
    paired=[]
    for k in stages:
        for left,right in zip(panel[k,0],panel[k,1]):
            if left['team']!='primary'or left['kind']!='implicit':continue
            j=left['idx']
            assert right['idx']==j
            def joint(stage):
                return [panel[stage,h][j]for h in (0,1)]
            def both(stage):return int(all(v['correct']for v in joint(stage)))
            def same(stage):
                a,b=joint(stage)
                return int(a['valid']and b['valid']and a['choice']==b['choice'])
            strict=int('shuffle'in stages and both('initial')and same('shuffle'))
            assert not (same(k)and both(k))
            paired.append(dict(model=left['model'],seed=left['seed'],stage=k,idx=j,tool=left['tool'],
                        u=left['u'],strict=strict,score=(left['correct']+right['correct'])/2,
                        both=both(k),same=same(k),both_valid=int(left['valid']and right['valid']),
                        either=int(left['correct']or right['correct']),center=(left['center']+right['center'])/2,
                        raw=(left['raw']+right['raw'])/2))
    return paired
def collect(m,seeds,stages,label):
    dest=DEST/('calls_'+m+label)
    dest.mkdir(exist_ok=True,parents=True)
    logs=defaultdict(list)
    rawkeys='correct exact json_ok public valid truncated slot override_ok omitted n_missing'.split()
    memkeys=[*METHODS,*['render_'+t for t in METHODS],'stored']
    for s in seeds:
        spec=fetch(s,'schema');test=fetch(s,'test');probes=fetch(s,'probes')
        panel={}
        for k,h in itertools.product(stages,(0,1)):
            info=dict(model=m,seed=s,h=h,stage=k)
            words,cut,z,charge=audit(m,s,h,k,test,probes,spec)
            programs,obs=extract(spec,probes,z)
            # Write only rankings in the portable policy. Fit without the evaluation label table.
            path=dest/f'policy_{s}_{h}_{k}.json'
            path.write_text(compact(programs['center']))
            assert loads(path)==programs['center']
            charge.update(policy=sha(path),size=path.stat().st_size)
            logs['cost'].append(charge)
            labels=fetch(s,'truth')
            panel[k,h]=list(point_tests(s,h,info,test,spec,words,cut,programs,labels))
            for g,row in policies(s,h,info,spec,test,programs,labels,k in ['initial','shuffle','familiar','fresh']):
                logs[g].append(row)
            primary=[v for v in panel[k,h]if v['team']=='primary']
            logs['drafts'].extend(primary)
            logs['transfer'].extend([v for v in panel[k,h]if v['team']!='primary'])
            for name,v in [('calls',primary),('other',[z for z in panel[k,h]if z['team']!='primary'])]:
                for slot in ['tool','all']:
                    metrics=rawkeys+(memkeys if name=='calls'else [])
                    keys=['model','seed','h','stage','team','kind']+(['tool']if slot=='tool'else [])
                    for t in grouped(v,keys,metrics):
                        if slot=='all':t.update(tool='all')
                        logs[name+'_agents'].append(t)
            sets=defaultdict(list)
            for row in primary:
                if row['kind']=='implicit':sets[row['tool'],row['u']].append(row)
            assert len(sets)==80 and all(len(x)==8 for x in sets.values())
            for (tool,u),block in sets.items():
                logs['all8'].append(dict(**info,tool=tool,u=u,**{
                    metric:int(all(w[metric]for w in block))for metric in ['correct','center','raw','stored']}))
            print('checked',m,s,h,k,'truncated',charge['truncated'],round(charge['seconds'],2),flush=True)
        logs['pairs'].extend(make_pairs(panel,stages))
    summaries=[('calls','calls_agents',['stage','tool','team','kind'],rawkeys+memkeys),
          ('other','other_agents',['stage','tool','team','kind'],rawkeys),
          ('bindings','profiles',['stage','method'],['correct','position','reciprocal']),
          ('strict8','all8',['stage'],['correct','center','raw','stored']),
          ('learning','episodes',['stage','method'],['mistakes','first','edits','remaining','identified','turns'])]
    for name,items,cols,vals in summaries:
        if not logs[items]:continue
        splits=list(grouped(logs[items],['model','seed',*cols],vals))
        logs[name+'_split']=splits
        logs[name+'_mean']=list(grouped(splits,['model',*cols],vals,True))
        pairs=defaultdict(dict)
        for row in splits:
            ident=tuple(row[key]for key in ['model','seed',*cols[1:]])
            pairs[ident][row['stage']]=row
        diffs=[]
        for key,g in pairs.items():
            for left,right in [('steady','shuffle'),('shuffle','initial'),('familiar','shuffle'),('familiar','permuted'),
                               ('fresh','shuffle'),('fresh','randomized'),('familiar','fresh')]:
                if left in g and right in g:
                    diffs.append(dict(**dict(zip(['model','seed',*cols[1:]],key)),arm=left,base=right,**{
                        v:g[left][v]-g[right][v]for v in vals}))
        if diffs:
            logs[name+'_diff']=diffs
            logs[name+'_effects']=list(grouped(diffs,['model','arm','base',*cols[1:]],vals,True))
    for subset in ('all','strict'):
        block=[v for v in logs['pairs']if subset=='all'or v['strict']]
        if not block:continue
        for result in grouped(block,['model','stage'],['score','both','same','either','both_valid','center','raw']):
            n=len({(v['seed'],v['u'],v['tool']) for v in block if v['stage']==result['stage']})
            logs['paired_mean'].append(dict(**result,subset=subset,groups=n))
    for name,v in logs.items():
        if v:save(dest/(name+'.csv'),v)
    for row in logs['calls_mean']:
        if row['kind']=='implicit'and row['tool']=='all':
            print(row['stage'],*[round(100*row[t],2)for t in ('correct','exact','valid','raw','center','stored')])
    print('verified calls',m,len(logs['cost']),len(logs['drafts']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7','olmo1full','olmo7full'))
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--stages',choices=STAGES,nargs='+',default=STAGES)
    p.add_argument('--label',default='')
    a=p.parse_args()
    assert 'initial'in a.stages and (a.label or tuple(a.seeds)==SEEDS and tuple(a.stages)==STAGES)
    collect(a.model,a.seeds,a.stages,a.label)
