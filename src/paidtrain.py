"""389. A full closed loop. All proposals precede feedback on the block.
The final checks run in other processes. These runs never score development."""
from paid import ROOT,HOME,OUT,read,write,sha,public,args,init,block,order,start,memory,assemble,apply,refit,take,trainrows
from streamjudge import oracle,checks
from schoolscore import execute,partition
from schoollm import scripts as old,tokenize,verify,teach,save,decode
from exercisecheck import records
import sys,os,itertools,numpy as np,collections,json
def name(a):return f'rare389_{a.size}_{a.arm}_{a.seed}'
def files(s):
    code=('streams','streamjudge','paid','paidtrain','draftcheck','draftexec','sql_guard','refresh','querybasis','retune',
        'versiontests','classpanel','queryoracle','exercisecheck','schoolscore','agent_signals','graph_tasks','judgment')
    return old(s)+[ROOT/'src'/(f+'.py')for f in code]+[ROOT/'notes'/(f+'.md')for f in
        ('381_simulation','383_skip','384_loop_pre','389_rare_pre','349_execute_pre')]
def inputs(s):
    return {p.name:sha(p)for p in [HOME/'manifest.json',HOME/'prompts.json',HOME/f'choices{s}.json',HOME/f'obs{s}.json']}|checks(s,4)
def bodies(env,archive,U):
    z,look=memory(env,archive,U)
    return {k:[[u,z[u][i]]for u in U]for i,k in enumerate('DGM')},look
def generated(env,r,d,a,archive,U):
    q,look=bodies(env,archive,U)
    dec={};cost={}
    for key,req in q.items():
        path=d/(key+'.jsonl')
        info=decode(r,req,path,limit=a.limit)
        dec[key]=records(r.tok,path,req,info)
        print('decoded',d.name,key,info,flush=True)
        cost[key]=dict(hash=sha(path),cost=info)
    records_u={u:[dec[key][u]for key in q]for u in U}
    return records_u,dict(cost=cost,lookup=write(d/'retrieved.json',look))
def learn(env,a,r,d,W,t):
    rows,steps=trainrows(env,a,W,t)
    z=tokenize(r.tok,rows)
    # Carry parameters between generations while restarting optimizer moments.
    import torch
    with torch.no_grad():
        for init,actual in zip(r.initial,r.params):init.copy_(actual)
    before=verify(r,z)
    trace=teach(r,z,steps,a.peak)
    after=verify(r,z)
    w=save(r,d/'adapter.safetensors')
    return dict(train=write(d/'training.json',dict(steps=steps,stats=trace)),adapter=w,before=before,after=after,
        inputs=sum(k['input']for k in trace),outputs=sum(k['output']for k in trace))
def run(s,arm,seed):
    from lmcore import make_run,now
    from skill_prior import get_reader
    import torch
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3)
    a=args(s,arm,seed);t0=now();d=make_run(name(a),a,files(s))
    v=public();env=init(v);test=v['dev']
    assert len(test)==1244 and len(v['stream'])==5747
    data=inputs(s);begin=oracle(s)
    print('setup',s,arm,seed,round(now()-t0,1),flush=True)
    r=get_reader('olmo'+s,a.seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    history=[];archive=[];harness=None;stages=[]
    for t in range(1,a.blocks+1):
        f=d/str(t);f.mkdir()
        U=block(v,a,t)
        if t==1:
            train=start(s,v,U);num=0
        else:train=follow
        obs,fp,calls=assemble(v,U,train,execute,partition)
        decisions=apply(env,U,obs,harness)
        pub=write(f/'public.json',dict(ids=U,calls=calls,panel=obs,policy=decisions))
        send,close=begin(U,fp,obs)
        step=take(a,t,U,obs,decisions,send);close()
        # The observed service log is saved for later audits, never read by training.
        receipt=write(f/'history.json',dict(events=step.log,W=step.W,M=step.M,harness=[z['uid']for z in step.H]))
        history.extend(step.H);archive.extend(step.M)
        print('stage',s,arm,t,len(step.W),len(step.M),len(step.H),sum(z['skip']for z in step.log),
            sum(int(z['grade']or 0)for z in step.log),round(now()-t0,1),flush=True)
        harness=refit(env,history)
        ctrl=write(f/'controller.json',harness)
        state=learn(env,a,r,f,step.W,t)
        print('post',s,arm,t,round(harness['grad'],6),state['inputs'],state['outputs'],round(now()-t0,1),flush=True)
        more=block(v,a,t+1)if t<a.blocks else[]
        ids=more+test
        examples,ev=generated(env,r,f,a,archive,ids)
        follow={u:examples[u]for u in more}
        monitor={u:examples[u]for u in test}
        # Deployment ignores all grades. The same compiled choices are recorded on every generation.
        panels,_,cost=assemble(v,test,monitor,execute,partition)
        policy=apply(env,test,panels,harness)
        dev=write(f/'deployment.json',dict(ids=test,panel=panels,policy=policy,calls=cost))
        time=round(now()-t0,2)
        peak=torch.cuda.max_memory_allocated()/2**20
        record=write(f/'stage.json',dict(public=pub,history=receipt,controller=ctrl,**state,**ev,
              deployment=dev,elapsed=time,peak=peak))
        stages.append(record)
        print('completed_stage',s,arm,seed,t,time,round(peak,2),flush=True)
    print('complete',s,arm,seed,round(now()-t0,2),write(d/'complete.json',dict(job=os.environ['SLURM_JOB_ID'],
        inputs=data,stages=stages,cudnn=torch.backends.cuda.cudnn_sdp_enabled())),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
