"""310. Generate trials, fit a scoring program and episodic store, practice and then rewrite."""
import os
if __name__=='__main__':
    os.environ['OPENBLAS_CORETYPE']='HASWELL'
import sys,time,argparse,numpy as np,json
from types import SimpleNamespace
from pathlib import Path
from shop_trials import (ROOT,OUT,propose,play,teach,progress,simulator,lex,split,codes,lists,MODES,Browser,read,write,sha)
from shop_frozen import Cache
from shop_writer import shapes,refit,terms,strategy,deploy,choose,batch,DEPLOYS
from shop_action import publish,publication
def ingredients():
    return codes()+[ROOT/'src'/(p+'.py')for p in ('shop_frozen','shop_writer','shop_train','skill_prior','device_eval',
        'lmcore','agent_signals','archive_fit','successor','joint_fit','rule_fit','fresh_fit','graph_tasks')]+[ROOT/'notes/310_forks_pre.md']
def name(a):
    return f'fork310_{a.size}{a.pool}_{a.n}_{a.policy}_{a.deploy}_{a.seed}_{a.tag}'
def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('size',choices=['0','1','7','13']);p.add_argument('pool',choices=['A','B']);p.add_argument('n',type=int)
    p.add_argument('policy',choices=['off','uniform','hard','local','portable','neural','returns'])
    p.add_argument('deploy',choices=['local','portable']);p.add_argument('tag')
    p.add_argument('--alpha',type=float,default=1.);p.add_argument('--charge',type=float,default=.05)
    p.add_argument('--beta',type=float,default=.2);p.add_argument('--target',type=float,default=.5)
    p.add_argument('--memory',type=float,default=4.);p.add_argument('--program',type=float,default=.25)
    p.add_argument('--price',type=float,default=.003);p.add_argument('--lr',type=float,default=3.e-5)
    p.add_argument('--steps',type=int,default=24);p.add_argument('--pairs',type=int,default=16)
    p.add_argument('--seed',type=int,default=310);p.add_argument('--loss',choices=['anchor','pair'],default='anchor')
    p.add_argument('--only',action='store_true');p.add_argument('--noissue',action='store_true')
    p.add_argument('--variants',nargs='+',choices=DEPLOYS,default=['full','model','bare','rules','portable','mixed'])
    a=p.parse_args()
    if a.size=='0':
        assert a.policy=='off'
        a.variants=['full','rules']
    assert a.variants[0]=='full'and len(a.variants)==len(set(a.variants))and a.n>0 and a.n%4==0
    return a
def trainer(r,v,plan):
    rows=plan['samples']
    if not rows:return []
    import torch
    from torch.nn import functional as F
    t=time.monotonic()
    save=[]
    y=torch.tensor([1,0]*len(rows[0]['index']),device='cuda')
    large=r.net.config.hidden_size>3000
    if large:r.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for i,b in enumerate(rows):
        prompts=batch(v,b)
        par=torch.tensor(b['params'],device='cuda',dtype=torch.float32)
        def loss(z,_):
            logit=(z[:,1]-z[:,0]).reshape(-1,2)
            if not b['anchor']:return F.softplus(.5+logit[:,1]-logit[:,0]).mean()
            lo,hi,u=par.T
            return 2.*(u*F.softplus(lo-logit[:,0])+(1.-u)*F.softplus(logit[:,1]-hi)).mean()
        x=r.step(r.encode(prompts),y,loss)
        save.append(x)
        if (i+1)%12==0:print('practice',i+1,x.tolist(),round(time.monotonic()-t,1),flush=True)
    if large:r.net.gradient_checkpointing_disable()
    z=torch.stack(save).detach().cpu().numpy()
    assert np.isfinite(z).all()and np.mean(z[:,1]>0)>.8
    r.net.eval()
    return z.tolist()
def neat(obj):
    return json.loads(json.dumps(obj,default=lambda v:v.item(),allow_nan=False))
def build(a,r,dev=None):
    if a.size=='0':return Cache(lambda prompts:np.zeros(len(prompts)))
    from device_eval import fixed
    r.net.eval()
    return Cache(lambda prompts:fixed(r,prompts,48))
def run(a):
    start=time.monotonic()
    from lmcore import make_run
    tag=name(a)
    print('start',tag,vars(a),flush=True)
    d=make_run(tag,a,ingredients())
    w=Browser('train')
    groups=split(w,a.pool,a.n)
    params=terms(a)
    reader=None
    gap=None
    if a.size!='0':
        from skill_prior import get_reader
        reader=get_reader('olmo'+a.size,a.seed,d,a.lr)
        tests=list(w.query(groups[0][0]).texts)
        reader.check_suffix(tests);gap=reader.verify(reader.encode(tests))
    def save(id,x):return write(d/(id+'.json'),neat(x))
    def counts():return reader.counts.copy()if reader is not None else dict(train=0,eval=0,steps=0,train_padded=0,eval_padded=0)
    def dt():return time.monotonic()-start
    cache=build(a,reader)
    current=None;archive=[];states=[];calls=[]
    def seal_cache():
        calls.append(dict(table=save('cache'+str(len(calls)),cache.raw),stats=cache.stats.copy(),counts=counts()))
    with simulator()as verify:
        for i,group in enumerate(groups):
            k='b'+str(i)+'_'
            t0=dt()
            collect=lex(w)if current is None else current.point(w,cache,'full')
            trials,menus=propose(w,group,collect,a.seed)
            acts=save(k+'actions',trials)
            t1=dt()
            rewards=play(trials,verify)
            coins=save(k+'returns',rewards)
            delta=teach(trials,menus,rewards,only=a.only)
            summary=progress(trials,rewards,delta)
            print('experiences',i,summary,round(dt(),1),flush=True)
            archive.extend(delta)
            obs=save(k+'new',[v.pack()for v in delta])
            channels=shapes(w,archive)
            assert all(c.f.n for c in channels.values())
            # A uniform learner does not need a prefit. We charge this diagnostic to all active learners.
            how=strategy(a)if a.policy!='off'else deploy(a)
            pre=refit(params,channels,cache,*how)
            first=save(k+'pre',pre.save())
            plan=choose(a,pre,i)
            log=save(k+'plan',plan)
            print('teaching',i,len(archive),[round(pre.parts[k].fit.stats['mass'],2)for k in MODES],
                 [z.get('active')for z in plan['selectors'].values()],len(cache.raw),round(dt(),1),flush=True)
            t2=dt()
            if plan['samples']:seal_cache()
            losses=trainer(reader,pre,plan)
            t3=dt()
            path=save(k+'loss',losses)
            if losses:cache=build(a,reader)
            if losses or how!=deploy(a):current=refit(params,channels,cache,*deploy(a))
            else:current=pre
            live=save(k+'post',current.save())
            states.append(dict(ids=group,actions=acts,returns=coins,new=obs,pre=first,plan=log,loss=path,post=live,
                    stats=summary,counts=counts(),archive=len(archive),clock=[t0,t1,t2,t3,dt()]))
            save(k+'record',states[-1])
            print('issued',i,[current.parts[k].fit.stats['edits']for k in MODES],len(cache.raw),round(dt(),1),flush=True)
    adapter=None;peak=0
    if reader is not None and counts()['train']:
        reader.save(d/'adapter')
        adapter=sha(d/'adapter'/'adapter_model.safetensors')
    train_end=counts()
    digest={};devtime=dt()
    if not a.noissue:
        v=Browser('dev')
        assert set(v.uids).isdisjoint(w.uids)
        for arm in a.variants:
            pos=len(cache.stats);key=tag+'_'+arm
            actions=current.issue(v,cache,arm)
            sig=publish(v,key,actions,ingredients(),dict(arm=arm,learner=tag,run=d.name,costs=cache.stats[pos:]))
            digest[key]=sig
            print('predicted',key,sig,len(cache.raw),round(dt(),1),flush=True)
    seal_cache()
    if reader is not None:
        import torch
        peak=torch.cuda.max_memory_allocated()/2**20
    meta=dict(name=tag,scores=calls,states=states,dev=digest,counts=counts(),train_end=train_end,adapter=adapter,peak=peak,
          readout=gap,train=w.sigs,split=sha(lists()),wall=dt(),devtime=dt()-devtime)
    stamp=save('done',meta)
    print('complete',d.name,stamp,counts(),round(dt(),2),flush=True)
if __name__=='__main__':run(arguments())
