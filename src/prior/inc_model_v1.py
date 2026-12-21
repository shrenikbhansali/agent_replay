"""First, request-only or withheld inference. Test keys are physically separate."""
from inc import *
import argparse
import torch
from lmcore import Reader,now,make_run,meta,sha
import reload


def stage_indices(sid,stage):
    assignment=load(link(sid,'first'))
    task,model,seed=CASES[sid]
    assert [assignment[k] for k in ['id','task','model','seed']]==[sid,task,model,seed]
    assert assignment['plan']==digest(ROOT/'notes/55_impossible.md')
    side=arrays(directory(sid)/'assignment.npz',assignment['file'])['side']
    full=np.arange(TEST[task])
    if stage=='first':
        return {k:full[side==int(k!='old')] for k in SNAPS},None
    req=load(link(sid,'review'))
    req_idx=arrays(directory(sid)/'request.npz',req['file'])
    out=RUNS/req['trained']
    assert req['first']==digest(out/'complete.json')
    if stage=='validation':
        commit=load(link(sid,stage))
        assert commit['request']==digest(link(sid,'review'))
        assert commit['estimates']==digest(directory(sid)/'estimates.csv')
        assert commit['review']==digest(RUNS/commit['completed']/'complete.json')
    orders={}
    for k in SNAPS:
        x=full[side!=int(k!='old')]
        w=req_idx[k]
        assert np.array_equal(w,np.intersect1d(x,w)) and len(w)<=(2 if k=='old' else 1)*assignment['budget']
        orders[k]=w if stage=='review' else np.setdiff1d(x,w)
    return orders,out


class Exp:
    def __init__(self,args):
        self.args=args
        self.task,self.model,self.seed=CASES[args.sid]
        self.tag=name(self.task,self.model,self.seed)
        self.out=make_run('inc_'+args.stage+'_'+self.tag,args,[__file__,ROOT/'src/inc.py',ROOT/'src/inc_prep.py',
                    ROOT/'src/inc_tokens.py',ROOT/'src/reload.py',ROOT/'notes/55_impossible.md'])
        file,desc=base_files(self.model)
        cfg=load(desc)
        assert digest(ROOT/f'env/{self.model}.json')==cfg['meta']
        assert cfg['source']==load(DEST/'extraction.json')['inputs.jsonl.gz']
        z=arrays(file,cfg['file'])
        self.info=cfg
        self.x=z['tokens'];self.l=z['lengths']
        self.a=self.task
        self.b=1-self.task
        self.r=Reader(self.model,self.seed,self.out,labels=ANSWERS,target='all',rank=8,lr=1e-4)
        assert self.r.ids==cfg['letters']==z['letters'].tolist()
        self.r.reset()
        self.records=dict(tag=self.tag,sid=args.sid,stage=args.stage,input=digest(desc),device=self.r.device,
                          assignment=digest(link(args.sid,'first')),signature=args.signature,adapter={},infer={},train={})
        if args.stage=='first':
            # Read only training labels in the GPU worker
            self.train=arrays(DEST/'train.npz',load(DEST/'extraction.json')['train.npz'])
            self.part=[self.train[f'index_{s}_{self.seed}'] for s in SETS]
            assert min(v.min() for v in self.part)>=sum(TEST)
            self.r.check_suffix([PREFIX+'a short example'+SUFFIX])
            self.records['check']=self.r.verify(self.batch(self.part[self.a][:2]))
        self.buf={}

    def batch(self,ids):
        size=self.l[ids]
        n=int(size.max())
        return (torch.as_tensor(self.x[ids,:n],device='cuda',dtype=torch.long),
                torch.as_tensor(size-1,device='cuda',dtype=torch.long),int(size.sum()))

    def fit(self,snap):
        r=self.r
        task=self.a if snap=='old' else self.b
        if snap!='old':
            p=self.out/'old'
            reload.restore(r,p,as_initial=True)
            r.reset()
        examples=self.part[task].reshape(256,16)
        if snap=='rehearsal':
            chosen=np.random.default_rng(self.seed+859123).permutation(self.part[self.a])[:512]
            examples=np.concatenate([examples,chosen.reshape(256,2)],axis=1)
        r.counts={k:0 for k in r.counts}
        start=now()
        curves=[]
        for i,ids in enumerate(examples):
            y=self.train['y'][ids-sum(TEST)]
            assert np.all((0<=y)&(y<18))
            curves.append(r.step(self.batch(ids),torch.as_tensor(y,dtype=torch.long,device='cuda')))
            if (i+1)%64==0:
                avg=torch.stack(curves[-64:]).mean(0).cpu().tolist()
                print(snap,'step',i+1,'loss/norm',avg,'s',round(now()-start,2))
        dur=now()-start
        part=self.out/snap
        part.mkdir()
        r.save(part/'adapter')
        loss=torch.stack(curves).cpu().numpy()
        assert np.isfinite(loss).all()
        np.savez(part/'optim.npz',examples=examples,loss=loss)
        self.records['train'][snap]=dict(seconds=dur,examples=int(examples.size),source=digest(DEST/'train.npz'),
            optim=digest(part/'optim.npz'),**r.counts)
        self.records['adapter'][snap]=digest(part/'adapter'/'adapter_model.safetensors')
        meta(part/'saved.json',self.records['train'][snap])
        self.records['train'][snap]['peak_mib']=torch.cuda.max_memory_allocated()/2**20

    @torch.inference_mode()
    def evaluate(self,snap,rows,new=False):
        r=self.r
        key=('new_' if new else '')+snap
        use=self.b if new else self.a
        ix=rows+sum(TEST[:use])
        assert (rows>=0).all() and (rows<TEST[use]).all() and len(np.unique(rows))==len(rows)
        r.net.eval()
        logits=np.empty((len(rows),18),dtype=np.float32)
        count=0
        padded=0
        start=now()
        tokmax=22528 if self.model=='olmo7' else 24576
        seq=np.argsort(-self.l[ix],kind='stable')
        while count<len(ix):
            size=min(256,tokmax//int(self.l[ix[seq[count]]]))
            assert size>=2
            j=seq[count:count+size]
            batch=self.batch(ix[j])
            logits[j]=r.logits(batch).cpu().numpy()
            padded+=batch[0].numel();count+=len(j)
            if count//16000!=(count-len(j))//16000:print('running',key,count,'of',len(ix),'s',round(now()-start,1))
        elapsed=now()-start
        assert np.isfinite(logits).all()
        ties=int(np.sum((logits==logits.max(axis=1,keepdims=True)).sum(1)>1))
        data=dict(n=len(rows),tokens=int(self.l[ix].sum()),padded=padded,seconds=elapsed,ties=ties,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        self.records['infer'][key]=data
        self.buf[key+'_rows']=rows
        self.buf[key]=logits
        print(key,data)

    @torch.inference_mode()
    def replay(self,snap,out):
        r=self.r
        r.net.eval()
        if out==self.out:
            e=self.buf[snap+'_rows'][:96]
            base=self.buf[snap][:len(e)]
        else:
            with np.load(out/'data.npz') as z:
                e=z[snap+'_rows'][:96];base=z[snap][:len(e)]
        assert len(e)>0
        ids=e+sum(TEST[:self.a])
        check=[];tokens=0
        for j in np.array_split(ids,4):
            batch=self.batch(j)
            check.append(self.r.logits(batch).cpu().numpy());tokens+=batch[0].numel()
        new=np.concatenate(check)
        diff=float(np.abs(new-base).max())
        flips=int((new.argmax(1)!=base.argmax(1)).sum())
        print('control',snap,len(ids),diff,flips)
        assert diff<.05 and flips==0
        self.records['infer'][snap].update(replay=len(ids),replay_tokens=int(self.l[ids].sum()),
                                            replay_padded=tokens,max_error=diff,replay_flips=flips)

    def run(self,orders,trained):
        for snap in SNAPS:
            if self.args.stage=='first':
                self.fit(snap)
            else:
                ad=digest(trained/snap/'adapter'/'adapter_model.safetensors')
                assert ad==load(trained/'complete.json')['adapter'][snap]
                self.records['adapter'][snap]=ad
                reload.restore(self.r,trained/snap)
            self.evaluate(snap,orders[snap])
            self.replay(snap,self.out if trained is None else trained)
            if self.args.stage=='validation' and snap!='old':
                self.evaluate(snap,np.arange(TEST[self.b]),new=True)
        np.savez(self.out/'data.npz',**self.buf)
        self.records['output']=digest(self.out/'data.npz')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('sid',type=int)
    p.add_argument('stage',choices=PHASES)
    p.add_argument('signature')
    args=p.parse_args()
    t=now()
    assert args.signature==digest(link(args.sid,args.stage))
    orders,trained=stage_indices(args.sid,args.stage)
    print('worker',args.sid,args.stage,args.signature,'requested',list(map(len,orders.values())))
    e=Exp(args)
    e.run(orders,trained)
    e.records.update(total_s=now()-t,setup_s=e.r.setup)
    meta(e.out/'complete.json',e.records)
    print('complete',e.out.name,e.records['total_s'])


if __name__=='__main__':main()
