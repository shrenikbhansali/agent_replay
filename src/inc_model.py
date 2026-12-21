"""First, request-only or withheld inference. Test keys are physically separate."""
from inc import *
import argparse
import torch
from lmcore import Reader,now,make_run,meta,sha
import reload
import shutil

SOURCE=(7761554,7761557,7761555,7761558,7761556,7761559,7761552,7761553)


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
        self.out=make_run('inc2_'+args.stage+'_'+self.tag,args,[__file__,ROOT/'src/inc.py',ROOT/'src/inc_prep.py',
                    ROOT/'src/inc_tokens.py',ROOT/'src/reload.py',ROOT/'notes/55_impossible.md',ROOT/'notes/56_fixed_shapes.md'])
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

    def recover(self):
        path=RUNS/f'inc_first_{self.tag}_{SOURCE[self.args.sid]}'
        old=path/'old'
        if not (old/'saved.json').exists():
            self.fit('old')
            return
        assert load(path/'args.json')==vars(self.args)
        assert digest(path/'code/inc_model.py')==digest(ROOT/'src/prior/inc_model_v1.py')
        assert digest(path/'code/lmcore.py')==digest(ROOT/'src/lmcore.py')
        prev=load(path/'environment.json')
        cur=load(self.out/'environment.json')
        for field in ['model','tunable','rank','target','choices','ids','seed','adapter','base','readout']:
            assert prev[field]==cur[field],field
        meta_old=load(old/'saved.json')
        assert meta_old['source']==digest(DEST/'train.npz')
        assert meta_old['optim']==digest(old/'optim.npz')
        with np.load(old/'optim.npz') as z:
            assert np.array_equal(z['examples'],self.part[self.a].reshape(256,16))
            assert np.isfinite(z['loss']).all() and z['loss'].shape==(256,2)
        shutil.copytree(old,self.out/'old')
        reload.restore(self.r,self.out/'old')
        self.records['adapter']['old']=digest(self.out/'old'/'adapter'/'adapter_model.safetensors')
        self.records['train']['old']=dict(meta_old,source_run=path.name)
        print('restored old checkpoint',path.name,self.records['adapter']['old'])

    @torch.inference_mode()
    def fixed(self,ids,width):
        assert 0<len(ids)<=64
        assert np.all(self.l[ids]<=width)
        buff=np.full((64,width),self.info['pad'],dtype=np.int32)
        upto=min(width,self.x.shape[1])
        buff[:len(ids),:upto]=self.x[ids,:upto]
        idx=np.zeros(64,dtype=int)
        idx[:len(ids)]=self.l[ids]-1
        values=self.r.logits((torch.as_tensor(buff,device='cuda',dtype=torch.long),
                  torch.as_tensor(idx,device='cuda',dtype=torch.long),int(self.l[ids].sum())))
        return values[:len(ids)].cpu().numpy()

    @torch.inference_mode()
    def pack(self,ix,test=False):
        self.r.net.eval()
        logits=np.empty((len(ix),18),dtype=np.float32)
        count=0
        padded=0
        rows=0
        start=now()
        widths=np.array([160,192,224,264])
        b=np.searchsorted(widths,self.l[ix])
        assert (b<4).all()
        for group,width in enumerate(widths):
            seq=np.flatnonzero(b==group)
            if test:seq=seq[::-1]
            while len(seq):
                n=1 if test and count==0 else 64
                j,seq=seq[:n],seq[n:]
                logits[j]=self.fixed(ix[j],int(width))
                count+=len(j)
                rows+=64
                padded+=int(width)*64
                if count//16000!=(count-len(j))//16000:print('running',count,'of',len(ix),'s',round(now()-start,1))
        assert count==len(ix) and np.isfinite(logits).all()
        return logits,rows,padded,now()-start

    @torch.inference_mode()
    def evaluate(self,snap,rows,new=False):
        key=('new_' if new else '')+snap
        use=self.b if new else self.a
        ix=rows+sum(TEST[:use])
        assert (rows>=0).all() and (rows<TEST[use]).all() and len(np.unique(rows))==len(rows)
        logits,physical,padded,elapsed=self.pack(ix)
        ties=int(np.sum((logits==logits.max(axis=1,keepdims=True)).sum(1)>1))
        data=dict(n=len(rows),tokens=int(self.l[ix].sum()),padded=padded,dummy=physical-len(rows),
                seconds=elapsed,ties=ties,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        self.records['infer'].setdefault(key,{}).update(data)
        self.buf[key+'_rows']=rows
        self.buf[key]=logits
        print(key,data)

    @torch.inference_mode()
    def replay(self,snap,out):
        if out==self.out:
            rows=self.controls[snap][:96]
            ids=rows+sum(TEST[:self.a])
            base,n,p,t=self.pack(ids)
        else:
            with np.load(out/'data.npz') as z:
                rows=z[snap+'_rows'][:96];base=z[snap][:len(rows)]
            ids=rows+sum(TEST[:self.a])
            n=p=0
        assert len(ids)>0
        new,n2,p2,t=self.pack(ids,True)
        diff=float(np.abs(new-base).max())
        flips=int((new.argmax(1)!=base.argmax(1)).sum())
        print('control',snap,len(ids),diff,flips)
        assert diff<1e-4 and flips==0
        m=2 if out==self.out else 1
        self.records['infer'][snap]=dict(replay=m*len(ids),replay_tokens=m*int(self.l[ids].sum()),
            replay_padded=p+p2,replay_dummy=n+n2-m*len(ids),max_error=diff,replay_flips=flips)
        return base

    def run(self,orders,trained):
        self.controls=orders
        for snap in SNAPS:
            if self.args.stage=='first':
                if snap=='old':self.recover()
                else:self.fit(snap)
            else:
                ad=digest(trained/snap/'adapter'/'adapter_model.safetensors')
                assert ad==load(trained/'complete.json')['adapter'][snap]
                self.records['adapter'][snap]=ad
                reload.restore(self.r,trained/snap)
            primary=self.replay(snap,self.out if trained is None else trained)
            self.evaluate(snap,orders[snap])
            if trained is None:
                check=float(np.abs(primary-self.buf[snap][:len(primary)]).max())
                print('full check',snap,check)
                assert check<1e-4 and (primary.argmax(1)==self.buf[snap][:len(primary)].argmax(1)).all()
                self.records['infer'][snap]['full_diff']=check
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
