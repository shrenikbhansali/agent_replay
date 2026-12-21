"""Frozen benchmark transfer. Group the small readouts on one GPU. No benchmark code or API calls."""
from api_data import ROOT,read,sha
from bf_prompts import requests,file
from api_seeds import SEEDS,identify,METHODS
from api_replay import proof,state
from api_collect import arguments,generate
from lmcore import meta,make_run,now,seed_all
import argparse,torch,numpy as np
def rank(a,d):
    from api_rank import ask
    from skill_prior import get_reader,score
    data=read(file('subset'))
    text=[ask(x['q'],k)for x in data.values()for k in x['pages']]
    r=get_reader(a.model,a.seed,d)
    r.check_suffix(text[:2])
    diff=r.verify(r.encode(text[:3]))
    vals=score(r,text,a.batch)
    np.save(d/'scores.npy',vals)
    assert np.isfinite(vals).all()and r.counts['train']==0
    return dict(n=len(vals),score=sha(d/'scores.npy'),readout=diff)
def restore(net,path):
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    raw=load_file(str(path),device='cpu')
    miss=set_peft_model_state_dict(net,raw)
    assert not miss.unexpected_keys and not any('lora_'in k for k in miss.missing_keys)
    actual=get_peft_model_state_dict(net)
    assert actual.keys()==raw.keys()
    assert all(actual[k].dtype==w.dtype and torch.equal(actual[k].cpu(),w) for k,w in raw.items())
def emit(a,d):
    from solver_collect import init
    from solver_student import trainable
    tok,base,_=init(a.model)
    allruns={}
    def decode(tag,code=None):
        dd=d/tag;dd.mkdir()
        inf=generate(a,tok,base,dd,requests())
        if code is not None:
            folder,bank,audit=state(code,3)
            inf.update(proof=sha(proof(code)),adapter=sha(folder/'adapter_model.safetensors'))
        meta(dd/'done.json',inf)
        allruns[tag]=inf
        print(tag,inf['prompts'],inf['output'],round(inf['seconds'],2),flush=True)
    if a.seed==268:decode('base')
    net,params=trainable(base)
    for pol in METHODS:
        code=identify(f'{a.model[-1]}-{pol}-{a.seed}')
        path,bank,audit=state(code,3)
        restore(net,path/'adapter_model.safetensors')
        net.eval();base.config.use_cache=True
        decode(pol,code)
    return dict(runs=allruns)
def run(a):
    seed_all(a.seed)
    tick=now()
    dst=make_run(f'bf273_{a.model}_{a.mode}_{a.seed}',a,[__file__,ROOT/'notes/273_external_pre.md',
        *[ROOT/'src'/f'{p}.py'for p in ('api_data','bf_prompts','api_prompts','api_collect','api_rank','api_seeds',
                                        'solver_student','solver_collect','api_replay','skill_prior')]])
    obj=rank(a,dst)if a.mode=='rank'else emit(a,dst)
    obj.update(subset=sha(file('subset')),wall=now()-tick,model=a.model)
    meta(dst/'done.json',obj)
    print('completed benchmark',a.mode,a.model,a.seed,round(obj['wall'],1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('mode',choices=['rank','emit'])
    arguments(p);p.set_defaults(seed=268)
    run(p.parse_args())
