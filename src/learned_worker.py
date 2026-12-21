"""A local, uncached evaluation service. No census grades used in acquisition."""
import argparse
import os
import torch
from learned_service import *
import learned_plan
import reload
from lmcore import Reader,make_run,now


class Service:
    def __init__(self,args):
        self.cfg=cfg=check_launch(args.stage,args.signature)
        self.args=args
        self.sid=sid=args.sid
        self.band=band=args.band
        model,seed=STREAMS[sid]
        self.source=confirm(sid,cfg)
        self.root=make_run(name(args.stage,sid,band),args,[PLAN,*[ROOT/'src'/k for k in FILES]])
        assert load(self.root/'hashes.json')=={**cfg['code'],PLAN.name:digest(PLAN)}
        self.d=d=data(sid,band)
        assert d['x'].shape==(N,WIDTH)
        self.labels=d['key']
        self.net=net=Reader(model,seed,self.root,labels=options(model),target='all',rank=8)
        net.reset()
        assert gpu(sid) in net.device.lower() and d['letters'].tolist()==net.ids
        self.which=None
        self.events=[]
        self.files={}
        self.changes=[]
        self.controls=[]
        self.armed=False

    def set(self,i):
        if self.which==i:return
        start=now()
        snap=SNAPS[i]
        assert digest(self.source/snap/'adapter/adapter_model.safetensors')==self.cfg['trained'][str(self.sid)]['adapters'][snap]
        reload.restore(self.net,self.source/snap)
        self.net.net.eval()
        self.which=i
        self.changes.append(dict(slot=i,delay=now()-start))

    @torch.inference_mode()
    def read(self,idx):
        t=now()
        assert self.which is not None and len(idx)
        scores=np.empty((len(idx),2),np.float32)
        for i in range(0,len(idx),BLOCK):
            z=idx[i:i+BLOCK]
            x=np.full((BLOCK,WIDTH),int(self.d['pad']),np.int32)
            u=np.zeros(BLOCK,np.int64)
            x[:len(z)]=self.d['x'][z]
            u[:len(z)]=self.d['length'][z]-1
            batch=(torch.as_tensor(x,dtype=torch.long,device='cuda'),torch.as_tensor(u,device='cuda'),
                   int(self.d['length'][z].sum()))
            scores[i:i+len(z)]=self.net.logits(batch)[:len(z)].cpu().numpy()
        elapsed=now()-t
        assert np.isfinite(scores).all()
        padded=BLOCK*((len(idx)+BLOCK-1)//BLOCK)
        return scores,dict(n=len(idx),slots=padded,padded=padded*WIDTH,seconds=elapsed,
                          tokens=int(self.d['length'][idx].sum()),ties=int((scores[:,0]==scores[:,1]).sum()))

    def batch(self,arm,phase,locs):
        assert not self.armed
        self.armed=True
        serial=len(self.events)
        inp=f'order_{serial}.npz'
        out=f'response_{serial}.npz'
        charge=sum(len(idx)for idx in locs.values())
        assert charge>0
        if arm>=0:assert charge+sum(v['charge']for v in self.events if v['arm']==arm)<=N
        for i,idx in locs.items():
            assert 0<=i<=2 and idx.min()>=0 and idx.max()<N and len(np.unique(idx))==len(idx)
        self.files[inp]=save(self.root/inp,**{str(i):idx for i,idx in locs.items()})
        print('submitted',serial,arm,phase,charge,self.files[inp])
        answers={};timing={};reply={}
        for i,idx in locs.items():
            self.set(i)
            score,meta=self.read(idx)
            timing[str(i)]=meta
            answers[str(i)]=score
            reply[i]=score.argmax(1)!=self.labels[idx]
            # All controls are outside the acquired grades. Keep them
            # separate from the answers seen by the caller.
            if not any(x['arm']==arm and x['slot']==i for x in self.controls):
                repeat=idx[:BLOCK][::-1].copy()
                more,aux=self.read(repeat)
                p=f'repeat_{arm}_{i}.npz'
                self.files[p]=save(self.root/p,idx=repeat,scores=more)
                self.controls.append(dict(arm=arm,slot=i,wave=serial,path=p,**aux))
        self.files[out]=save(self.root/out,**answers)
        self.events.append(dict(input=inp,output=out,phase=phase,arm=arm,charge=charge,timing=timing))
        self.armed=False
        return reply

    def audit(self,arm):
        def buy(phase,new,prev):
            locs={}
            if len(new):locs[0]=new
            if len(prev):locs[1]=prev;locs[2]=prev
            z=self.batch(arm,phase,locs)
            y=z.get(0,np.zeros(0,bool))
            x=np.stack([z[1],z[2]]) if len(prev) else np.empty((2,0),bool)
            return y,x
        record=learned_plan.run(self.sid,self.band,arm,buy)
        assert sum(v['charge'] for v in self.events if v['arm']==arm)==record['cost']
        f=f'estimate_{arm}.json'
        self.files[f]=info_line(self.root/f,record)
        print('committed estimate',arm,record['cost'],record['rounds'],self.files[f])

    def validate(self):
        req=validation_request(self.sid,self.band)
        for i in range(3):
            idx=req[f'missing{i}']
            anchor=req[f'anchor{i}']
            if len(idx):self.batch(-1,'missing',{i:idx})
            if len(anchor):self.batch(-2,'anchor',{i:anchor})

    def run(self):
        start=now()
        if self.args.stage=='paid':
            for arm in sequence(self.sid,self.band):self.audit(arm)
        else:
            self.validate()
        elapsed=now()-start
        rec=dict(**ident(self.sid,self.band),stage=self.args.stage,elapsed=elapsed,setup=self.net.setup,
            gpu_name=self.net.device,changes=self.changes,controls=self.controls,events=self.events,files=self.files,
            peak=int(torch.cuda.max_memory_allocated()),signature=self.args.signature,job=os.environ['SLURM_JOB_ID'])
        print('complete',stamp(self.root/'done.json',rec),'time',round(elapsed,2))


if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('stage',choices=['paid','validation'])
    q.add_argument('sid',type=int,choices=range(6))
    q.add_argument('band',type=int,choices=range(2))
    q.add_argument('signature')
    Service(q.parse_args()).run()

