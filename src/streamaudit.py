"""384. Replay one-bit releases and controller fits from scratch. No new outcomes reach the learner.
Seals the reconstructed labels of committed examples, generation hashes and public steps."""
from streamtrain import ROOT,OUT,read,write,sha,public,args,init,name,files,inputs,block,order,start,assemble,apply,refit,take,trainrows,bodies
from streamjudge import oracle
from schoollm import tokenize,adjust
from schoolscore import execute,partition
from panelverify import records,verify_model,tokenizer
from streams import NS
import sys,math,collections,json,numpy as np
def runpath(a):
    [p]=(ROOT/'runs').glob(name(a)+'_*/complete.json')
    return p.parent
def dest(a):return OUT/name(a)
def seal(a):return dest(a)/'replay.json'
def manifest(a):
    d=runpath(a)
    return dict(source=sha(d/'complete.json'),files={p.name:sha(p)for p in [*files(a.size),ROOT/'src'/'streamaudit.py',
        ROOT/'src'/'panelverify.py']})
def stage(d,t,z):
    f=d/str(t)
    r=read(f/'stage.json')
    assert z['stages'][t-1]==sha(f/'stage.json')
    for key,q in [('public','public.json'),('history','history.json'),('controller','controller.json'),
        ('adapter','adapter.safetensors'),('train','training.json'),('lookup','retrieved.json'),('deployment','deployment.json')]:
        assert sha(f/q)==r[key],(t,key)
    return f,r
def inspect(a):
    d=runpath(a);z=read(d/'complete.json')
    assert not z['cudnn']and read(d/'args.json')==vars(a)and d.name.endswith('_'+z['job'])
    assert z['inputs']==inputs(a.size)and len(z['stages'])==a.blocks
    h=read(d/'hashes.json')
    assert h=={q.name:sha(q)for q in files(a.size)}and all(sha(d/'code'/k)==v for k,v in h.items())
    return d,z
def verified(a):
    d,z=inspect(a);r=read(seal(a))
    assert r['bound']==manifest(a)
    return d,z,r
def checktrain(tok,a,env,d,r,f,t,W):
    import torch
    from safetensors import safe_open
    rows,steps=trainrows(env,a,W,t)
    data=tokenize(tok,rows)
    tr=read(f/'training.json')
    assert tr['steps']==steps and len(steps)==len(tr['stats'])
    assert r['before']<.025 and r['after']<.025
    for j,(idx,st)in enumerate(zip(steps,tr['stats'])):
        assert st['lr']==adjust(j,len(steps),a.peak)and math.isfinite(st['grad'])and 0<st['loss']<100
        assert st['input']==sum(len(data[i][1])for i in idx)and st['output']==sum(len(data[i][2])for i in idx)
    for k in ['input','output']:assert r[k+'s']==sum(x[k]for x in tr['stats'])
    with safe_open(f/'adapter.safetensors',framework='pt',device='cpu')as model:
        n=0
        for k in model.keys():
            x=model.get_tensor(k)
            assert 'lora_'in k and x.dtype==torch.float32 and torch.isfinite(x).all()
            n+=x.numel()
        assert n==read(d/'environment.json')['tunable']
    return len(steps)
def checkgen(tok,env,archive,ids,r,f):
    q,look=bodies(env,archive,ids)
    assert look==read(f/'retrieved.json')and set(q)==set(r['cost'])
    z={}
    for k,req in q.items():
        p=f/(k+'.jsonl')
        assert sha(p)==r['cost'][k]['hash']
        z[k]=records(tok,p,req,r['cost'][k]['cost'])
    return {u:[z[k][u]for k in q]for u in ids}
def run(s,arm,seed):
    a=args(s,arm,seed)
    assert not seal(a).exists()
    tok=tokenizer(s);d,z=inspect(a)
    verify_model(tok,s,d,a.seed)
    v=public();env=init(v);test=v['dev']
    assert set(v['work'][u]['db']for u in v['stream']).isdisjoint(v['work'][u]['db']for u in test)
    begin=oracle(s)
    trace=[];archive=[];history=[];harness=None
    for t in range(1,a.blocks+1):
        U=block(v,a,t)
        f,r=stage(d,t,z)
        docs=start(s,v,U)if t==1 else {u:gen[u]for u in U}
        obs,fp,calls=assemble(v,U,docs,execute,partition)
        choice=apply(env,U,obs,harness)
        assert read(f/'public.json')==dict(ids=U,calls=calls,panel=obs,policy=choice)
        # Mask the private grade unless the requested action exactly equals the logged action.
        rec=read(f/'history.json')
        exp={k['uid']:k for k in rec['events']}
        assert [e['uid']for e in rec['events']]==order(a,t,U)
        send,close=begin(U,fp,obs)
        def limited(u,j):
            assert exp[u]['send']==j
            b=send(u,j)
            assert b==exp[u]['grade']
            return b
        result=take(a,t,U,obs,choice,limited);close()
        assert rec==dict(events=result.log,W=result.W,M=result.M,harness=[q['uid']for q in result.H])
        for u,q in result.M+result.W:
            assert exp[u]['grade']==1 and obs[u]['docs'][exp[u]['send']]['sql']==q
        assert all(x['bit']==exp[x['uid']]['grade']and x['action']==choice[x['uid']]['inc']for x in result.H)
        history.extend(result.H);archive.extend(result.M)
        h=refit(env,history);harness=read(f/'controller.json')
        assert h.keys()==harness.keys()and np.allclose(h['w'],harness['w'],atol=2.e-5,rtol=2.e-5)
        assert abs(h['loss']-harness['loss'])<1.e-4
        n=checktrain(tok,a,env,d,r,f,t,result.W)
        more=block(v,a,t+1)if t<a.blocks else[]
        gen=checkgen(tok,env,archive,more+test,r,f)
        obs,fp,cost=assemble(v,test,{u:gen[u]for u in test},execute,partition)
        policy=apply(env,test,obs,harness)
        assert read(f/'deployment.json')==dict(ids=test,panel=obs,policy=policy,calls=cost)
        summary=dict(phase=t,steps=n,W=len(result.W),M=len(result.M),H=len(result.H),
            actions=sum(x['send']>=0 for x in result.log),redirections=sum(x['skip']for x in result.log),
            committed=sum(x['grade']or 0 for x in result.log),train_in=r['inputs'],train_out=r['outputs'],
            eval_in=sum(k['cost']['input']for k in r['cost'].values()),
            eval_out=sum(k['cost']['output']for k in r['cost'].values()),time=r['elapsed'])
        trace.append(summary)
        print('reproduced',s,arm,seed,summary,flush=True)
    print('frozen',s,arm,seed,write(seal(a),dict(bound=manifest(a),stages=trace)))
if __name__=='__main__':run(*sys.argv[1:])
