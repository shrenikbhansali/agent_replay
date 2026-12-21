"""Neural practice from verified multistep plans. Only the requested schedule, public menus and accepted trace ids."""
import argparse,sys,numpy as np,torch
import torch.nn.functional as F
from lmcore import meta,sha,now,make_run,seed_all
from skill_prior import get_reader,score
from graph_public import AREACODES,ROOT,text,queries,paths,load
from graph_tasks import OUT,read
METHODS=('uniform','ce','hard','marginal','cycle','local','joint')
def scheduled(a):
    key=f'{a.model}_{a.area}_{a.method}_{a.collector}_{a.version}_{a.seed}'
    p=OUT/f'study279_{key}.json'
    record=OUT/f'approvals278_{a.model}_{a.area}_{a.collector}.json'
    info=read(p)
    assert sha(record)==info['log']
    assert (info['method'],info['model'],info['area'],info['src'],info['seed'])==(a.method,a.model,a.area,a.collector,a.seed)
    assert info['steps']==len(info['batches'])==96 and info['batch']==16
    plans=read(record)['plans']
    return key,info,plans,p,record
def grouped(z,labels,groups,mode):
    if mode=='ce':return F.cross_entropy(z,labels)
    diff=(z[:,1]-z[:,0]).reshape(-1,2)
    h=.5+diff[:,1]-diff[:,0]
    if mode not in ('cycle','joint'):return F.softplus(h).mean()
    lengths=[l for l,f in groups]
    chunks=torch.split(h,lengths)
    return sum(F.softplus((ch.sum()-fee)/n)*n for ch,(n,fee)in zip(chunks,groups))/len(h)
def encode_batch(area,records,batch):
    return [text(area,records['stream',uid],i,j)for uid,good,bad in batch['pairs']for i,j in (good,bad)]
def prepare(a,r,bank,log,entries):
    area=AREACODES[a.area]
    items=[]
    for batch in log['batches']:
        row=encode_batch(area,entries,batch)
        assert len(row)==2*log['batch']
        items.append(row)
        for u,i,j in batch['pairs']:
            k='nodes'if batch['mode']=='node'else'links'
            assert bank[u]['passed']==1 and i in bank[u][k] and j not in bank[u][k]
    r.check_suffix(items[0]);diff=r.verify(r.encode(items[0][:2]))
    return items,diff
def practice(r,method,items,batches):
    tic=now()
    labels=torch.tensor([1,0]*(len(items[0])//2),device='cuda')
    costs=[]
    for idx,(sentences,meta_)in enumerate(zip(items,batches)):
        batch=r.encode(sentences)
        def criterion(z,y):return grouped(z,y,meta_['groups'],method)
        log=r.step(batch,labels,criterion)
        costs.append(log)
        if (idx+1)%16==0:print('fit',idx+1,log.tolist(),int(torch.cuda.max_memory_allocated()/2**20),round(now()-tic,1),flush=True)
    stats=torch.stack(costs).cpu().numpy()
    assert np.isfinite(stats).all()and np.sum(stats[:,1]>0)>=.95*len(stats)
    return stats
def evaluate(a,r,bs,keys):
    area=AREACODES[a.area]
    tic=now()
    names=[len(bs[k]['menu']) for k in keys]
    seq=[t for key in keys for t in queries(area,bs[key])]
    assert len(seq)==sum(m*m for m in names)
    slots=np.argsort(list(map(len,seq)),kind='stable')
    scores=np.empty(len(seq),np.float32)
    for lo in range(0,len(slots),4096):
        ix=slots[lo:lo+4096];work=[seq[int(q)]for q in ix]
        n=a.batch if len(work[-1])<=1200 else max(16,a.batch//2)
        scores[ix]=score(r,work,n)
        print('evaluated',lo+len(ix),round(now()-tic,2),flush=True)
    return scores,names
def run(a):
    tic=now()
    key,log,bank,profile,record=scheduled(a)
    out=make_run(f'g279_{key}_{a.tag}',a,[__file__,ROOT/'notes/279_cycles_pre.md',ROOT/'notes/279_cycles_implementation.md',
        *[ROOT/'src'/f'{s}.py'for s in ('graph_tasks','graph_split','graph_public','graph_cycles','short_walks',
                  'graph_store','agent_signals','skill_pressure','skill_prior','solver_data')]])
    area=AREACODES[a.area]
    bs=load(area)
    files=paths(area)+[profile,record]
    r=get_reader(a.model,a.seed,out,lr=a.lr)
    initial=[v.clone()for v in r.params]
    seq,diff=prepare(a,r,bank,log,bs)
    if a.checkpoint:r.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    print('ready',key,len(bank),len(seq),round(now()-tic,1),flush=True)
    losses=practice(r,a.method,seq,log['batches'])
    assert r.counts['train']>0 and r.counts['steps']==len(seq)
    if a.checkpoint:r.net.gradient_checkpointing_disable()
    r.net.eval()
    norm=sum(float((v.detach()-a0).square().sum())for v,a0 in zip(r.params,initial))**.5
    assert norm>0 and np.isfinite(norm)
    r.save(out/'adapter')
    np.save(out/'loss.npy',losses)
    print('updated',r.counts['steps'],round(norm,4),round(now()-tic,1),flush=True)
    keys=[k for k in bs if k[0]=='dev'or k[1]in bank]
    assert len(keys)==len(bank)+sum(k[0]=='dev'for k in bs)
    vals,names=evaluate(a,r,bs,keys)
    np.save(out/'scores.npy',vals)
    meta(out/'done.json',dict(model=a.model,area=a.area,seed=a.seed,method=a.method,keys=keys,shapes=names,
         readout=diff,train_l2=norm,counts=r.counts,files={f.name:sha(f)for f in files},code=key,
         scores=sha(out/'scores.npy'),adapter=sha(out/'adapter'/'adapter_model.safetensors'),
         loss=sha(out/'loss.npy'),wall=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',key,len(vals),r.counts,round(now()-tic,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('area',choices=AREACODES)
    p.add_argument('method',choices=METHODS)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=279)
    p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--version',default='t')
    p.add_argument('--collector',default='both')
    p.add_argument('--checkpoint',action='store_true')
    run(p.parse_args())
