"""305. Online co-learning with a priced replay and teacher. Predictions and decisions before labels."""
from teach_numpy import select
if __name__=='__main__':select()
import argparse,numpy as np,time
from port_live import (Meta,State,Scores,terms,phase,serve,scaled,
   AREACODES,ROOT,required,read,write,sha,blocks,boards,original,PassBit,prior,approved,markers,pack,
   rulebook,files,start,MODES)
from teach_state import label,choose,refresh,exposure,ingredients
from live_data import logapproved,scores,locate,unpack
from graph_public import text,load
from graph_train import encode_batch
from lmcore import make_run,now,meta
from skill_prior import get_reader
from device_eval import fixed,fast
import torch
from torch.nn import functional as F
def train_loss(z,kind,params):
    value=(z[:,1]-z[:,0]).reshape(-1,2)
    if kind=='pair':return F.softplus(.5+value[:,1]-value[:,0]).mean()
    assert kind=='anchor'
    lo,hi,p=params.T
    return 2.*(p*F.softplus(lo-value[:,0])+(1.-p)*F.softplus(value[:,1]-hi)).mean()
def train(q,r,records,plan):
    seq=plan['batches']
    if not seq:return np.empty((0,2))
    assert r is not None
    start0=now()
    ts=[]
    labels=torch.tensor([1,0]*q.pairs,device='cuda')
    if q.size=='7':r.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for i,b in enumerate(seq):
        texts=encode_batch(AREACODES[q.area],records,b)
        assert len(texts)==2*q.pairs
        param=torch.tensor(b['params'],device='cuda',dtype=torch.float32)
        encoded=r.encode(texts)
        def fun(z,y):return train_loss(z,b['kind'],param)
        value=r.step(encoded,labels,fun)
        ts.append(value)
        if (i+1)%12==0:print('weight',i+1,value.tolist(),round(now()-start0,2),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    if q.size=='7':r.net.gradient_checkpointing_disable()
    paths=torch.stack(ts).detach().cpu().numpy()
    assert np.isfinite(paths).all()and np.mean(paths[:,1]>0)>.8
    r.net.eval()
    return paths
def run(q):
    init=now()
    name=label(q);model='olmo'+q.size
    print('begin',name,vars(q),flush=True)
    d=make_run(name,q,ingredients())
    area=AREACODES[q.area]
    stream=boards(area,'stream');groups=blocks(stream)
    verify=PassBit(area,stream)
    data=load(area)
    first=original(model,q.area,groups[0])
    r=None if q.policy=='off'else get_reader(model,q.seed,d,q.lr)
    fixed_scores=scores(model,area)if r is None else None
    readout=0.
    if r:
        examples=[text(area,data['stream',u],0,0)for u in list(groups[0])[:3]]
        r.check_suffix(examples);readout=r.verify(r.encode(examples))
    def save(file,arr):
        p=d/f'{file}.npy';np.save(p,arr)
        return sha(p)
    def counts():return dict(r.counts)if r else dict(train=0,eval=0,steps=0,train_padded=0,eval_padded=0)
    charges=[]
    def reader(needed,reason):
        t0=now()
        split='dev'if reason=='dev'else'stream'
        prev=counts()
        if not r:
            values=np.array([fixed_scores[split,u][ij]for u,ij in needed])
        else:
            messages=[text(area,data[split,u],*ij)for u,ij in needed]
            r.net.eval()
            values=(fixed if q.device=='bucket'else fast)(r,messages,q.batch)
        assert len(needed)==len(values)
        charges.append(dict(reason=reason,n=len(needed),steps=prev['steps'],wall=now()-t0,
          tokens=counts()['eval']-prev['eval'],padded=counts()['eval_padded']-prev['eval_padded']))
        return values
    initial=save('boot',pack(stream,groups[0],first,full=True))
    cache=Scores(reader,prior(first))
    charges.append(dict(reason='prior',n=len(cache.values),steps=0,wall=0.,tokens=0,padded=0))
    lines=[];book={};archive={};current=None
    for idx,group in enumerate(groups):
        s0=now();t0=len(charges)
        before=list(archive)
        book.update({u:rulebook(b,area)for u,b in group.items()})
        if idx==0:output=start(area,group,first)
        else:
            u,bound=current.state.emit(stream,book,group)
            output=serve(group,u,bound,current.cal,cache,dense=q.dense)
        digest=save(f'pred{idx}',pack(stream,group,output))
        trial=verify.batch(group,output)
        feedback=write(d/f'feedback{idx}.json',trial)
        step=markers(trial)
        good=approved(trial)
        assert good and set(good).isdisjoint(archive)
        archive.update(good)
        step['actions']=sum(z['n']for z in charges[t0:]if z['reason'].startswith('service'))
        print('service',idx,step,len(archive),round(now()-init,1),flush=True)
        alg=Meta(stream,book,archive)
        pre=refresh(q,alg,cache)
        pre_cost=cache.save(d,f'pre{idx}');cache.log=[]
        teacher=pre.state.export(d,'teach'+str(idx))
        plan=choose(q,alg,pre,idx)
        tickets=write(d/f'lesson{idx}.json',plan)
        print('practice',idx,len(plan['batches']),[(k,z['used'],z['active'])for k,z in plan['selectors'].items()],
              pre_cost['n'],round(now()-init,1),flush=True)
        trace=train(q,r,data,plan)
        trace_hash=save(f'train{idx}',trace)
        weights=None
        if r and (q.checkpoints or idx==len(groups)-1):
            r.save(d/f'adapter{idx}')
            weights=sha(d/f'adapter{idx}'/'adapter_model.safetensors')
        if len(trace):cache=Scores(reader)
        if len(trace)or exposure(q)!=exposure(q,True):current=refresh(q,alg,cache,served=True)
        else:current=pre
        state=current.state.export(d,idx)
        review_cost=cache.save(d,f'post{idx}');cache.log=[]
        detail=dict(stage=idx,before=before,order=list(group),pred=digest,feedback=feedback,service=step,archive=len(archive),
           charges=charges[t0:],pre=pre_cost,post=review_cost,teacher=teacher,tickets=tickets,pre_cal=pre.cal,pre_fit=pre.history,
           public=state,cal=current.cal,fit=current.history,updates=trace_hash,adapter=weights,counts=counts(),wall=now()-s0)
        lines.append(write(d/f'stage{idx}.json',detail))
        print('published',idx,state['plan']['code'],state['plan']['live'],review_cost['n'],round(now()-init,1),flush=True)
    dev=boards(area,'dev')
    assert set(dev).isdisjoint(stream)
    coords=list(locate(dev,dev))
    raw=reader(coords,'dev')
    dh=save('dev',raw);public=unpack(dev,dev,raw)
    book.update({u:rulebook(b,area)for u,b in dev.items()})
    cheap,width=current.state.emit({**stream,**dev},book,dev)
    val=scaled(dev,dict(zip(coords,raw)),current.cal,width)
    ready=save('deployment',pack(dev,dev,{u:cheap[u]+val[u]for u in dev}))
    result=dict(name=name,files={p.name:sha(p)for p in files(argfile(q))},stages=lines,boot=initial,dev=dh,deployed=ready,
               costs=charges,readout=readout,counts=counts(),wall=now()-init,peak=torch.cuda.max_memory_allocated()/2**20 if r else 0.)
    meta(d/'done.json',result)
    print('complete',name,result['counts'],sum(z['n']for z in charges),round(result['wall'],1),flush=True)
def argfile(q):
    from types import SimpleNamespace
    return SimpleNamespace(area=q.area)
def parse():
    p=argparse.ArgumentParser()
    p.add_argument('size',choices=['1','7']);p.add_argument('area',choices=['m','h'])
    p.add_argument('policy',choices=['off','portable','neural','memory','duplicate','live','uniform','skip','half','hard'])
    p.add_argument('deploy',choices=['portable','live']);p.add_argument('cost');p.add_argument('acquire',choices=['full','sparse'])
    p.add_argument('tag');p.add_argument('--seed',type=int,default=299)
    p.add_argument('--alpha',type=float,default=1.)
    p.add_argument('--steps',type=int,default=24);p.add_argument('--pairs',type=int,default=16)
    p.add_argument('--lr',type=float,default=3.e-5);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--cal',type=int,default=96);p.add_argument('--price',type=float,default=.003)
    p.add_argument('--program',type=float,default=.25);p.add_argument('--memory',type=float,default=4.)
    p.add_argument('--loss',choices=['anchor','pair'],default='anchor');p.add_argument('--explore',type=float,default=0.)
    p.add_argument('--device',choices=['bucket','fast'],default='fast')
    p.add_argument('--dense',action='store_true');p.add_argument('--checkpoints',action='store_true')
    args=p.parse_args()
    assert args.explore==0 and args.steps>0 and args.cal>0 and args.alpha>=0.
    return args
if __name__=='__main__':run(parse())

