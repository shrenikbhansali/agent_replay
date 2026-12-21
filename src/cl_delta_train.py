"""Train first and second service cohorts on disjoint utterances and retain all fork logits."""
from cl_delta import *
from lmcore import Reader,make_run,meta,now
import argparse,torch
from reload import restore

class Pack:
    def __init__(self,reader,rows,batch=64):
        self.rows=rows
        self.fp=fp(rows)
        tok=reader.tok;self.batch=batch
        reader.check_suffix([x[0]for x in rows[:3]])
        self.label=np.array([x[1]for x in rows],dtype=np.int64)
        y=tok([x[0]for x in rows],padding=False,add_special_tokens=False,return_attention_mask=False).input_ids
        self.width=np.array([len(x)for x in y])
        assert self.width.min()>0 and self.width.max()<reader.net.config.max_position_embeddings
        a=np.full((len(y),8*((self.width.max()+7)//8)),tok.pad_token_id,dtype=np.int32)
        for j,x in enumerate(y):a[j,:len(x)]=x
        self.x=torch.tensor(a,device='cuda',dtype=torch.long)
        self.last=torch.tensor(self.width-1,device='cuda',dtype=torch.long)
        self.y=torch.tensor(self.label,device='cuda',dtype=torch.long)
    def batches(self):
        for j in range(0,len(self.rows),self.batch):
            s=slice(j,j+self.batch)
            w=self.width[s]
            yield (self.x[s,:8*((w.max()+7)//8)],self.last[s],int(w.sum())),self.y[s]
    def describe(self):
        return dict(rows=len(self.rows),tokens=int(self.width.sum()),max_length=int(self.width.max()),
                    tokens_per_batch=self.batch,fp=self.fp,roles=dict(Counter(x[3] for x in self.rows)),
                    views=dict(Counter(x[4] for x in self.rows)))

@torch.inference_mode()
def evaluate(r,pack):
    r.net.eval()
    logits=torch.cat([r.logits(x)for x,y in pack.batches()]).cpu().numpy().reshape(-1,len(VIEWS),3)
    gold=pack.label.reshape(-1,len(VIEWS))
    return logits,gold,metrics(logits,gold)

def experiment(args):
    t=now()
    parent=args.plan=='warm'
    assert parent==(args.parent is None)
    label=f'delta_{args.ds}_{args.model}_{args.seed}_{args.plan}_{args.replay}'
    paths=[__file__,ROOT/'src/cl_delta.py',ROOT/'src/reload.py',ROOT/'src/routes.py',
           ROOT/'notes/122_scope.md',ROOT/'notes/123_delta_pre.md',ROOT/'notes/123_delta_protocol.md']
    out=make_run(label,args,paths)
    r=Reader(args.model,args.seed,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    d=dict(hashes=sha(out/'hashes.json'),dataset=args.ds,model=args.model,seed=args.seed,
            plan=args.plan,replay=args.replay,policy=policy(args.ds,args.seed),eval={},device=r.device)
    if not parent:
        prev=ROOT/'runs'/args.parent
        j=json.loads((prev/'complete.json').read_text())
        assert (args.model,args.seed,args.ds,'warm',0)==tuple(j[k] for k in ('model','seed','dataset','plan','replay'))
        assert j['adapter']==sha(prev/'adapter'/'adapter_model.safetensors') and j['policy']==d['policy']
        assert all(sha(out/'code'/p.name)==sha(prev/'code'/p.name)for p in [ROOT/'src/cl_delta.py',ROOT/'src/lmcore.py'])
        d.update(parent=prev.name,parent_hash=sha(prev/'complete.json'))
        restore(r,prev,as_initial=True)
    r.reset()
    batch=B+args.replay
    train=Pack(r,stream(args.ds,args.seed,args.plan,args.replay),batch)
    ev={k:Pack(r,probes(args.ds,args.seed,k))for k in COHORTS}
    d['train']=train.describe()
    d['test']={k:v.describe() for k,v in ev.items()}
    print('train',d['train'])
    d['check']=r.verify(next(train.batches())[0])
    def assess(s):
        start=now()
        line={}
        for name,pack in ev.items():
            logits,gold,score=evaluate(r,pack)
            ids=[v[2]for v in pack.rows[::len(VIEWS)]]
            namefile=out/f'probe_{s}_{name}.npz'
            np.savez(namefile,logits=logits,gold=gold,ids=ids)
            line[name]=dict(sha=sha(namefile),score=score)
            print('step',s,name,score,round(now()-t,1))
        line['time']=now()-start
        d['eval'][str(s)]=line
        meta(out/f'step_{s}.json',line)
    if parent:assess(0)
    else:
        with torch.inference_mode():
            r.net.eval()
            z=r.logits(next(ev['old'].batches())[0]).cpu().numpy()
            with np.load(prev/f'probe_{N}_old.npz')as w:
                zz=w['logits'].reshape(-1,3)[:len(z)]
                d['reloaded_max']=float(abs(z-zz).max());d['reloaded_match']=float(np.mean(z.argmax(1)==zz.argmax(1)))
                print('reload',d['reloaded_max'],d['reloaded_match'])
                assert d['reloaded_max']<=.3 and d['reloaded_match']>=.96875
    log=[]
    train_s=0.
    start=now()
    for s,(x,y)in enumerate(train.batches(),1):
        log.append(r.step(x,y))
        if s%128==0:
            mean=torch.stack(log[-128:]).mean(0).cpu().tolist()
            print('train',s,mean,round(now()-t,1))
        if s in (N//2,N):
            train_s+=now()-start
            assess(s);start=now()
    assert s==N
    curve=torch.stack(log).cpu().numpy()
    assert np.isfinite(curve).all()
    np.save(out/'curve.npy',curve)
    nbytes=r.save(out/'adapter')
    d.update(curve=sha(out/'curve.npy'),total_s=now()-t,train_s=train_s,
        counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20,adapter=sha(out/'adapter'/'adapter_model.safetensors'),
        adapter_bytes=nbytes)
    meta(out/'complete.json',d)
    print('done',label,d['total_s'],train_s,r.counts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model')
    p.add_argument('seed',type=int);p.add_argument('plan',choices=PLANS)
    p.add_argument('--replay',type=int,default=0);p.add_argument('--parent')
    experiment(p.parse_args())

