"""Study 286. Periodic online updates of an OLMo adapter and an executable planner and residual archive."""
import argparse,time,json
from pathlib import Path
import numpy as np
from live_data import (AREACODES,boards,text,load,blocks,PassBit,logapproved,markers,pack,unpack,locate,
        codes,label,files,original,sha,write,read,approved,start,scores,ROOT)
from live_policy import Archive,SERVE,PRACTICE,criterion,rulebook
from lmcore import meta,make_run,now
import torch
from graph_train import prepare
from skill_prior import get_reader,score
from profile_run import practice
def ask(r,area,records,bs,ids,batch,plans=None):
    src='stream'if all(('stream',u)in records for u in ids)else'dev'
    sent=[text(area,records[src,u],*e)for u,e in locate(bs,ids,plans)]
    order=np.argsort(list(map(len,sent)),kind='stable')
    result=np.empty(len(sent),np.float32)
    tic=now()
    for lo in range(0,len(order),4096):
        ix=order[lo:lo+4096];work=[sent[int(k)]for k in ix]
        n=batch if len(work[-1])<=1200 else max(16,batch//2)
        result[ix]=score(r,work,n)
        if len(sent)>16000:print('scored',lo+len(ix),len(sent),round(now()-tic,2),flush=True)
    return result
def weight_size(r,initial):
    l2=torch.stack([(p.detach()-q).square().sum()for p,q in zip(r.params,initial)]).sum().sqrt()
    return float(l2)
def run(a):
    tick=now()
    name=label(a);area=AREACODES[a.area]
    print('setup',name,flush=True)
    out=make_run(name,a,codes())
    stream=boards(area,'stream')
    stages=blocks(stream)
    records=load(area)
    response=PassBit(area,stream)
    # Only first-block scores are read from the prior for trainable learners.
    frozen=a.practice=='off'
    if frozen:
        baseline=scores(a.model,area)
        first={u:baseline['stream',u]for u in stages[0]}
    else:first=original(a.model,a.area,stages[0])
    r=None if frozen else get_reader(a.model,a.seed,out,lr=a.lr)
    if r is not None:initial=[p.detach().clone()for p in r.params]
    plans={};archive={};issued=None;book={};cost=[]
    def counts():
        return dict(r.counts)if r is not None else dict(train=0,eval=0,train_padded=0,eval_padded=0,steps=0)
    def save(path,v):
        file=out/(path+'.npy')
        np.save(file,v)
        return sha(file)
    def collect(bs,ids,bank=None,phase='stream'):
        t0=now()
        kind='review'if bank is not None else phase
        flat0=counts()
        if r is None:
            z=pack(bs,ids,{u:baseline[phase,u]for u in ids},bank)
        else:z=ask(r,area,records,bs,ids,a.batch,bank)
        costs=dict(mode=kind,rows=len(ids),queries=len(z),wall=now()-t0,tokens=counts()['eval']-flat0['eval'],cached=frozen)
        cost.append(costs)
        print('batch',kind,len(ids),len(z),round(costs['wall'],2),'total',round(now()-tick,1),flush=True)
        return z,unpack(bs,ids,z,bank)
    logs=[]
    for idx,group in enumerate(stages):
        level=dict(stage=idx,order=list(group),prior=list(plans),counts0=counts())
        if idx==0:
            z=pack(stream,group,first,full=True)
            cost.append(dict(mode='first',rows=len(group),queries=len(z),wall=0.,tokens=0,cached=True))
            vals=first
            ready=start(area,group,vals)
        else:
            z,vals=collect(stream,group)
            book.update({u:rulebook(b,area)for u,b in group.items()})
            ready=issued.scores(stream,book,group,vals)
        level['public']=save(f'public{idx}',z)
        # Public scores and issued decisions are frozen before the limited-feedback object is used.
        level['decisions']=save(f'decisions{idx}',pack(stream,group,ready))
        attempts=response.batch(group,ready)
        level['log']=write(out/f'feedback{idx}.json',attempts)
        level['service']=markers(attempts)
        print('service',idx,level['service'],round(now()-tick,1),flush=True)
        good=approved(attempts)
        assert len(good)>0 and not set(plans).intersection(good)
        if idx==0:book.update({u:rulebook(stream[u],area)for u in good})
        plans.update(good)
        archive.update({u:vals[u]for u in good})
        assert list(plans)==list(archive)
        s=Archive(stream,book,plans).refresh(archive)
        plan=s.trainplan(a.practice,a.seed,idx)
        level['plan']=write(out/f'plan{idx}.json',plan)
        level['pool']=len(plans)
        print('lessons',idx,len(plans),[(x['used'],x['distinct'],x['fallback'])for x in plan['stats']],round(now()-tick,1),flush=True)
        if not frozen:
            seq,diff=prepare(a,r,logapproved(plans),plan,records)
            if a.checkpoint:r.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            trace,mae=practice(r,criterion(a.practice),seq,plan['batches'])
            if a.checkpoint:r.net.gradient_checkpointing_disable()
            r.net.eval()
            l2=weight_size(r,initial)
            assert np.isfinite(l2)and l2>0. and r.counts['steps']==24*(idx+1)
            level.update(loss=save(f'loss{idx}',trace),l2=l2,mae=mae,readout=diff)
            if a.all_checkpoints or idx==len(stages)-1:
                location=out/f'adapter{idx}'
                r.save(location)
                level['adapter']=sha(location/'adapter_model.safetensors')
            fresh,archive=collect(stream,plans,plans)
        else:
            # These addresses already have the current logits and no parameter was changed.
            fresh=pack(stream,plans,archive,plans)
            archive=unpack(stream,plans,fresh,plans)
        level['review']=save(f'review{idx}',fresh)
        issued=s.refresh(archive).issue(a.serve)
        level['state']=issued.publish(out,idx)
        level.update(wall=now()-tick,counts=counts())
        print('issued',idx,level['state']['code'],level['state']['live'],round(now()-tick,1),flush=True)
        logs.append(write(out/f'stage{idx}.json',level))
        del s
    dev=boards(area,'dev')
    assert not set(stream).intersection(dev)
    flat,devraw=collect(dev,dev,phase='dev')
    book.update({u:rulebook(b,area)for u,b in dev.items()})
    output=issued.scores({**stream,**dev},book,dev,devraw)
    ds=save('dev',flat);ps=save('deployment',pack(dev,dev,output))
    result=dict(name=name,stages=logs,dev=ds,deployed=ps,counts=counts(),costs=cost,wall=now()-tick,
          peak=0 if frozen else torch.cuda.max_memory_allocated()/2**20,files={f.name:sha(f)for f in files(a)})
    meta(out/'done.json',result)
    print('complete',name,counts(),sum(e['queries']for e in cost),round(now()-tick,1),flush=True)
def parse():
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('area',choices=AREACODES)
    p.add_argument('practice',choices=PRACTICE)
    p.add_argument('serve',choices=SERVE)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=286)
    p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--batch',type=int,default=80)
    p.add_argument('--all-checkpoints',action='store_true')
    p.add_argument('--checkpoint',action='store_true')
    return p.parse_args()
if __name__=='__main__':run(parse())
