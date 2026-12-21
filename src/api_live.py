"""Continual acquisition of tool skills. No multi-function downstream tasks in this process."""
import argparse,numpy as np,torch,json
from api_stream import REGIMES,Simulator,stage_keys,incorporate,held_pairs,consultations,analyze,lessons
from api_data import ROOT,read,sha,fn
from api_student import records
from api_collect import arguments,generate
from lmcore import make_run,now,meta,seed_all
from solver_collect import init
from solver_student import trainable
from solver_command import adapt
CODE=('api_stream','api_live','api_data','api_student','api_lessons','api_collect','api_prompts','api_bank','api_plan',
      'solver_collect','solver_student','solver_command','lmcore')
def runlabel(a):return f'api268_{a.model}_{a.policy}_{a.seed}_{a.tag}'
def sample(a,tok,base,dst,reqs):
    dst.mkdir()
    info=generate(a,tok,base,dst,reqs)
    replies={}
    with (dst/'calls.jsonl').open()as f:
        for line in f:
            it=json.loads(line)
            p=replies.setdefault(it['policy'],{})
            assert it['uid']not in p
            p[it['uid']]=it['response']
    meta(dst/'done.json',info)
    return replies,info
def run(a):
    start=now();seed_all(a.seed)
    data=read(fn('train','tasks'));pages=read(fn('train','pages'))
    sim=Simulator()
    files=[ROOT/'src'/f'{k}.py'for k in CODE if k!='lmcore']+[ROOT/'notes/268_live_pre.md',ROOT/'env'/f'{a.model}.json']
    d=make_run(runlabel(a),a,files)
    tok,base,spec=init(a.model)
    seed_all(a.seed)
    net,params=trainable(base)
    assert any('lora_A'in k for k,_ in base.named_parameters())
    stats=[];bank={};checks={};history=[];opt=None
    print('begin',a.model,a.policy,len(data),len(pages),round(now()-start,1),flush=True)
    for t in range(4):
        f=d/f'stage{t}';f.mkdir()
        keys=stage_keys(data,t)
        reqs=[(u,(data[u]['q'],data[u]['name'],pages[data[u]['name']]))for u in keys]
        net.eval()
        attempt,work=sample(a,tok,base,f/'work',[('work',reqs)])
        before=len(bank)+len(checks)
        incorporate(sim,data,t,attempt['work'],bank,checks)
        n=len(bank)+len(checks)-before
        print('accepted',t,n,len(bank),len(checks),flush=True)
        epi,trace=lessons(bank,pages,a.policy,history,t,a.bs*a.steps,a.seed)
        meta(f/'trace.json',trace)
        assert set(k for k,h,*other in trace).isdisjoint(checks)
        tensors=records(tok,epi)
        base.config.use_cache=False
        fit,loss,opt=adapt(base,net,params,tok,tensors,list(range(len(epi))),a.bs,a.lr,opt)
        np.save(f/'loss.npy',loss)
        net.save_pretrained(str(f/'adapter'),safe_serialization=True)
        adapter=sha(f/'adapter'/'adapter_model.safetensors')
        print('fit',t,n,fit['targets'],fit['vram'],round(fit['elapsed'],1),round(float(loss[:,0].mean()),4),flush=True)
        plan=held_pairs(checks,t,a.tests,a.seed)
        net.eval()
        pred,audit=sample(a,tok,base,f/'audit',consultations(checks,bank,pages,plan))
        history=analyze(checks,plan,pred)
        meta(f/'exams.json',history)
        stat=dict(t=t,bank=len(bank),reserved=len(checks),passed=n,work=work,fit=fit,audit=audit,
            adapter=adapter,trace=sha(f/'trace.json'),exam=sha(f/'exams.json'),loss=sha(f/'loss.npy'),
            answers={k:sum(r[k]for r in history)for k in pred},wall=now()-start)
        stats.append(stat)
        meta(f/'done.json',stat)
        print('stage',t,stat['answers'],round(stat['wall'],1),flush=True)
    meta(d/'done.json',dict(stats=stats,tasks=sha(fn('train','tasks')),pages=sha(fn('train','pages')),
         elapsed=now()-start,device=torch.cuda.get_device_name(),vram=torch.cuda.max_memory_allocated()/2**20))
    print('complete',a.model,a.policy,round(now()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('policy',choices=REGIMES)
    p.add_argument('tag')
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--lr',type=float,default=5.e-5)
    p.add_argument('--tests',type=int,default=192)
    arguments(p);p.set_defaults(seed=268)
    run(p.parse_args())
