"""Replay one exact live checkpoint on new requests with the four distinct context configurations."""
import argparse,torch
from lmcore import make_run,meta,seed_all,now
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
from solver_collect import init
from solver_student import trainable
from api_collect import arguments,generate
from api_data import ROOT,fn,read,sha
from api_plan import planfile
from api_replay import tag,proof,state
from api_lessons import retrieval
from api_stream import VIEWS
def attach(base,folder):
    settings=read(folder/'adapter_config.json')
    assert settings['r']==8 and settings['lora_alpha']==16 and settings['lora_dropout']==0.0
    net,params=trainable(base)
    raw=load_file(str(folder/'adapter_model.safetensors'),device='cpu')
    loaded=set_peft_model_state_dict(net,raw)
    assert not loaded.unexpected_keys and not any('lora_'in k for k in loaded.missing_keys)
    actual=get_peft_model_state_dict(net)
    assert actual.keys()==raw.keys()
    assert sum(w.numel()for w in raw.values())==sum(w.numel() for w in params)
    assert all(x.dtype==raw[k].dtype and torch.equal(x.cpu(),raw[k])for k,x in actual.items())
    print('restored',len(actual),sum(w.numel()for w in raw.values()),flush=True)
    net.eval()
    base.config.use_cache=True
    return net
def requests(split,guide,bank):
    data=read(fn(split,'tasks'));pages=read(fn('all','pages'));plan=read(planfile(split))
    assert sha(fn(split,'tasks'))==plan['tasks']
    search=retrieval(bank)
    for view in VIEWS:
        for mode in ('page','bare'):
            reqs=[]
            for u,x in data.items():
                for j in plan['plan'][u]['orders'][guide][1][:2]:
                    name=x['tools'][j]
                    p=pages[name]if mode=='page'else None
                    ex=search(x['q'],name)if view=='recall'else None
                    reqs.append((f'{u}-{j}',(x['q'],name,p,ex)))
            yield view+'_'+mode,reqs
def code(a):
    top=tag(a.model,a.policy,a.seed,a.version)
    return top,top.replace('api268_','api269_')+f'_{a.split}_{a.guide}_s{a.t}'
def run(a):
    seed_all(a.seed)
    tic=now()
    model_id,job=code(a)
    folder,bank,audit=state(model_id,a.t)
    files=[__file__,ROOT/'notes/269_forecast_pre.md',ROOT/'env'/f'{a.model}.json']+[
           ROOT/'src'/f'{k}.py'for k in ('api_data','api_plan','api_collect','api_prompts','api_stream','api_lessons','api_replay',
                       'solver_student','solver_collect')]
    d=make_run(job,a,files)
    tok,base,_=init(a.model)
    net=attach(base,folder)
    print('test',job,len(bank),len(audit),round(now()-tic,1),flush=True)
    s=generate(a,tok,base,d,requests(a.split,a.guide,bank))
    assert s['prompts']==8*len(read(fn(a.split,'tasks')))
    s.update(proof=sha(proof(model_id)),adapter=sha(folder/'adapter_model.safetensors'),tasks=sha(fn(a.split,'tasks')),
         pages=sha(fn('all','pages')),plan=sha(planfile(a.split)),wall=now()-tic)
    meta(d/'done.json',s)
    print('complete',job,s['prompts'],s['output'],round(s['wall'],2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('policy')
    p.add_argument('t',type=int)
    p.add_argument('split',choices=['dev','confirm'])
    p.add_argument('--version',default='a0')
    p.add_argument('--guide',default='olmo7')
    arguments(p);p.set_defaults(seed=268)
    run(p.parse_args())
