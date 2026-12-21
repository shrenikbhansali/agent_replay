"""Verify full runs at their committed endpoints before comparing returned notes."""
from cl_notes import *
from cl_notes_policy import generative,recover,selftest
from cl_notes_build import assemble,generate,verify,normal,tokens
from cl_delta_report import save,grouped
import numpy as np
import argparse,sys
from collections import defaultdict

@lru_cache(None)
def manifest():
    names,split=assemble()
    for s in SEEDS:
        data=generate(s,names,split)
        assert verify(s,data,split)==loads(PROOF)[str(s)]['count']
        for k,v in data.items():assert fetch(s,k)==v
    return sha(PROOF)

def check(m,s,h,k):
    f=folder(m,s,h,k)
    args=loads(f/'args.json')
    assert args==dict(model=m,seed=s,history=h,stage=k)
    info=loads(f/'complete.json');train=loads(f/'trained.json');env=loads(f/'environment.json')
    assert info['manifest']==manifest() and [info[c]for c in ('model','seed','h','stage')]==[m,s,h,k]
    assert train=={key:info[key]for key in train}
    assert env['target']=='full'and env['rank']==8
    for p,digest in loads(f/'hashes.json').items():assert sha(f/'code'/p)==digest
    assert info['stream']==sha(path(s,k,h))and info['tokens']==sha(path(s,'tokens_'+m))
    for key in ('answers','adapter','curve','scores'):
        file={'answers':'answers.json','adapter':'adapter/adapter_model.safetensors','curve':'curve.npy','scores':'scores.npy'}[key]
        assert info[key]==sha(f/file)
    if k in PARENT:
        parent=folder(m,s,h,PARENT[k])
        assert info['parent']==parent.name and info['parent_sha']==sha(parent/'complete.json')
        assert loads(f/'hashes.json')==loads(parent/'hashes.json')
    n=info['counts'];plan=loads(path(s,'tokens_'+m))
    assert n['steps']==STEPS and n['train']==plan['training'][stream(k,h)][0]
    assert n['train_padded']==plan['training'][stream(k,h)][3]
    assert info['train']['fp']==fp(fetch(s,k,h))
    assert info['test']==sha(path(s,'test')) and info['prompts']==fp(fetch(s,'test'))
    assert info['generated']['fp']==plan['test']and info['generated']['limit']==48
    answers=loads(f/'answers.json')
    assert len(answers['words'])==len(answers['ids'])==15*B
    valid=[info['eos']in v for v in answers['ids']]
    assert info['generated']['truncated']==valid.count(False)
    assert info['probes']==sha(path(s,'probes'))and info['bank']==sha(path(s,'bank'))
    assert info['scoring']['encoded']==plan['probe'][4]
    assert info['scoring']['rows_fp']==fp(pairs(s))
    assert info['scoring']['rows']==4*B*2*B
    scores=np.load(f/'scores.npy',allow_pickle=False)
    assert scores.shape==(4*B*2*B,2)and np.isfinite(scores).all()
    c=np.load(f/'curve.npy',allow_pickle=False)
    assert c.shape==(STEPS,2)and np.isfinite(c).all()
    pred,written=estimate(s,answers,scores)
    # Each first-cohort method emits one note per person, before reading any truth or question.
    diag=dict(model=m,seed=s,h=h,stage=k,run=f.name,metadata=sha(f/'complete.json'),
          memory=written,training=n['train'],fit=info['train_s'],decode=info['decode_s'],probe=info['probe_s'],
          seconds=info['seconds'],early=float(c[:48,0].mean()),late=float(c[-48:,0].mean()),truncated=valid.count(False))
    return diag,pred,valid

def estimate(s,answers,scores):
    z=scores.reshape(4,B,2*B,2)
    pred={t:dict(generative(answers['words'][5*B*j:5*B*(j+1)]))for j,t in enumerate(PHASES)}
    pred['A'].update(recover(fetch(s,'bank'),fetch(s,'exact'),z))
    assert len(pred['A'])==19 and all(len(v)==B for pool in pred.values()for v in pool.values())
    return pred,fp(pred)
def read_outputs(m,s,h,k):
    f=folder(m,s,h,k)
    d=loads(f/'complete.json')
    assert d['answers']==sha(f/'answers.json')and d['scores']==sha(f/'scores.npy')
    return estimate(s,loads(f/'answers.json'),np.load(f/'scores.npy',allow_pickle=False))

def evaluation(s,h,k,m,pred,valid):
    truth=fetch(s,'truth')
    pools={t:[normal(x)for x in a]for t,a in truth['rows'].items()}
    assert len(set(sum(pools.values(),[])))==3*B
    for j,t in enumerate(PHASES):
        for key,notes in pred[t].items():
            for i,v in enumerate(notes):
                idx=truth['maps'][h][i]if t=='A'else i
                y=truth['rows'][t][idx]
                p=normal(v);z=normal(y)
                g=key.startswith('free')
                valid_eos=valid[j*5*B+(int(key[-1])if g else 4)*B+i]if g or key=='seen'else True
                overlap=len(tokens(p)&tokens(z))/max(1,len(tokens(p)|tokens(z)))
                other=t=='A'and p==pools[t][truth['maps'][1-h][i]]
                yield dict(model=m,seed=s,h=h,stage=k,cohort=t,method='free'if g else key,view=key,i=i,
                      note=fp(v),correct=int(p==z and valid_eos),exact=int(v==y and valid_eos),
                      jaccard=overlap,other=int(other),a=int(p in pools['A']),b=int(p in pools['B']),c=int(p in pools['C']),
                      none=int(all(p not in pool for pool in pools.values())),truncated=int(not valid_eos))

def collect(m,seeds,stages,label):
    assert selftest()
    dest=OUT/('notes_'+m+label)
    logs=defaultdict(list);pred={}
    for s in seeds:
        for k,h in product(stages,(0,1)):
            diag,p,valid=check(m,s,h,k)
            logs['cost'].append(diag)
            pred[s,k,h]=p['A']
            logs['values'].extend(evaluation(s,h,k,m,p,valid))
        print('verified',s,len(logs['cost']),flush=True)
    index={(v['seed'],v['stage'],v['h'],v['i'],v['view']):v for v in logs['values']if v['cohort']=='A'}
    for (s,k,h,i,v),row in index.items():
        if h:continue
        other=index[s,k,1,i,v]
        same=normal(pred[s,k,0][v][i])==normal(pred[s,k,1][v][i])
        both=row['correct']*other['correct']
        assert not same or not both
        logs['pairs'].append(dict(model=m,seed=s,stage=k,method=row['method'],view=v,i=i,
                  same=int(same),both=both,bind=(row['correct']+other['correct']-row['other']-other['other'])/2))
    for nm,raw,cols,keys in [
        ('metric','values',['model','stage','cohort','method'],'correct exact jaccard other a b c none truncated'.split()),
        ('paired','pairs',['model','stage','method'],'same both bind'.split())]:
        logs[nm+'_split']=list(grouped(logs[raw],cols+['seed'],keys))
        logs[nm+'_mean']=list(grouped(logs[nm+'_split'],cols,keys,True))
    for k,t in product(stages,('free','seen','32_raw_4','32_center_4','32_match_4','64_match_4','64_c_match_4')):
        r,=[v for v in logs['metric_mean']if v['cohort']=='A'and v['stage']==k and v['method']==t]
        print(k,t,*(round(float(r[v]),5)for v in 'correct jaccard a b c'.split()))
    for name,rows in logs.items():save(dest/(name+'.csv'),rows)
    print('verified note writers',m,len(logs['cost']),len(logs['values']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7'))
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS,choices=SEEDS)
    p.add_argument('--stages',nargs='+',default=STAGES,choices=STAGES)
    p.add_argument('--label',default='')
    a=p.parse_args()
    assert a.label or tuple(a.seeds)==SEEDS and tuple(a.stages)==STAGES
    collect(a.model,a.seeds,a.stages,a.label)
