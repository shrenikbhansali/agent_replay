"""Fit a call writer to the agent's verified singles, then act on different multi-call requests."""
import argparse,gc,numpy as np,torch
from api_lessons import METHODS,loadlog,hashes,curriculum,evaluation
from api_prompts import encode
from api_collect import generate,arguments
from api_data import ROOT,read,sha
from lmcore import make_run,seed_all,now,meta
from solver_collect import init
from solver_student import trainable
from solver_command import adapt
def records(tok,episodes):
    inputs=encode(tok,[r for r,s in episodes])
    targets=tok([s for r,s in episodes],add_special_tokens=False).input_ids
    rows=[]
    for i,(x,y)in enumerate(zip(inputs,targets)):
        assert 0<len(y)<384 and tok.eos_token_id not in y and len(x)+len(y)<=1024
        rows.append((i,x,y+[tok.eos_token_id]))
    return rows
def run(a):
    start=now()
    seed_all(a.seed)
    m=a.source or a.model
    examples,pages=loadlog(m)
    inputs=hashes(m,a.split)
    label=f'api266_{a.split}_{a.model}_{m}_{a.method}_{a.seed}_{a.tag}'
    files=[__file__,ROOT/'env'/f'{a.model}.json',ROOT/'notes/266_binding_pre.md']+[
         ROOT/'src'/f'{k}.py'for k in ('api_lessons','api_collect','api_data','api_bank','api_plan','api_prompts',
             'solver_student','solver_command','solver_collect')]
    d=make_run(label,a,files)
    tok,base,spec=init(a.model)
    episodes,trace=curriculum(examples,pages,a.method,a.steps*a.bs,a.seed)
    training={}
    if episodes:
        seed_all(a.seed)
        net,params=trainable(base,a.rank)
        rows=records(tok,episodes)
        training,loss,opt=adapt(base,net,params,tok,rows,list(range(len(rows))),a.bs,a.lr)
        np.save(d/'loss.npy',loss)
        meta(d/'curriculum.json',trace)
        net.save_pretrained(str(d/'adapter'),safe_serialization=True)
        net.eval()
        base=net.merge_and_unload(safe_merge=True)
        del net,params,opt
        torch.cuda.empty_cache()
        training.update(adapter=sha(d/'adapter'/'adapter_model.safetensors'),unique=len(set(r[0]for r in trace)))
        print('fit',a.method,training,'loss',float(loss[:,0].mean()),flush=True)
    print('evaluate',a.model,m,a.method,a.split,len(examples),round(now()-start,1),flush=True)
    stats=generate(a,tok,base,d,evaluation(a,examples))
    stats.update(training=training,inputs=inputs,wall=now()-start,revision=spec['revision'])
    meta(d/'done.json',stats)
    print('complete',a.method,a.views,stats['prompts'],stats['output'],stats['peak'],round(stats['wall'],2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7','olmo13'])
    p.add_argument('split',choices=['dev','confirm'])
    p.add_argument('method',choices=METHODS)
    p.add_argument('tag')
    p.add_argument('--source',choices=['olmo1','olmo7'])
    p.add_argument('--views',nargs='+',choices=['plain','recall'],default=['plain'])
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--steps',type=int,default=96)
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--lr',type=float,default=5e-5)
    arguments(p)
    p.set_defaults(seed=266)
    run(p.parse_args())
