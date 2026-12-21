"""Validate stage readout, score available potential actions and expose no outcomes to the learner."""
import numpy as np,sys
from api_bank import completed,verify,load_calls
from api_replay import state,tag,proof
from api_data import ROOT,OUT,fn,sha,read,write,accepted
from api_plan import planfile
from api_policy import CONTEXT,CHOICES,INDICES
from api_report import evidence
def prefix(code,t,split='dev',guide='olmo7'):
    return code.replace('api268_','api269_')+f'_{split}_{guide}_s{t}'
def grade(code,t,split='dev',guide='olmo7'):
    model_id=prefix(code,t,split,guide)
    d=completed(model_id)
    a=read(d/'args.json')
    assert code==tag(a['model'],a['policy'],a['seed'],a['version'])
    assert a['t']==t and a['split']==split and a['guide']==guide
    adapter,bank,audit=state(code,t)
    stats,r=load_calls(d)
    verify(d,[k+'.py' for k in ['api_transfer','lmcore','api_data','api_plan','api_collect','api_prompts','api_stream',
              'api_lessons','api_replay','solver_student','solver_collect']])
    assert stats['proof']==sha(proof(code))and stats['adapter']==sha(adapter/'adapter_model.safetensors')
    assert stats['plan']==sha(planfile(split))and stats['tasks']==sha(fn(split,'tasks'))and stats['pages']==sha(fn('all','pages'))
    data,y,plan,docs,fresh,groups=evidence(split)
    assert stats['prompts']==8*len(data)
    rows={(z['uid'],z['policy']):z for z in r}
    assert len(rows)==len(r) and all(len(z['ids'])<=128 and (z['eos']or len(z['ids'])==128)for z in r)
    seen=set(x['name']for x in bank.values())
    table={};differ=0;checks=0
    for u,x in data.items():
        ii=plan[u]['orders'][guide][1][:2]
        names=[x['tools'][j]for j in ii]
        target={h['name']:h['arguments']for h in y[u]['answer']}
        out=[]
        for name,j in zip(names,ii):
            cfg=[]
            for c,lab in enumerate(CONTEXT):
                item=rows[f'{u}-{j}',lab]
                if c>=2 and name not in seen:
                    original=rows[f'{u}-{j}',CONTEXT[c-2]]
                    assert original['inp']==item['inp']
                    checks+=1;differ+=int(item['response']!=original['response'])
                    item=original
                correct=name in target and accepted(item['response'],target[name])
                cfg.append([int(correct),item['inp'],len(item['ids'])])
            out.append(cfg)
        table[u]=dict(names=names,index=ii,ok=int(set(names)==set(target)),calls=out,group=groups[u],**fresh[u])
    obj=dict(model_id=model_id,job=d.name,stats=stats,observations=table,missing=checks,changed=differ)
    write(OUT/(model_id+'.json'),obj)
    print(model_id,stats['prompts'],stats['output'],'different no-op',differ,checks,flush=True)
    return obj
def get(code,t,split='dev',guide='olmo7'):
    p=OUT/(prefix(code,t,split,guide)+'.json')
    if p.is_file():return read(p)
    return grade(code,t,split,guide)
def agent(arg):
    m,p=arg.split('-',1)
    return tag('olmo'+m,p)
if __name__=='__main__':
    for entry in sys.argv[1:]:
        lab,stages=entry.split('@')
        for t in stages:grade(agent(lab),int(t))
