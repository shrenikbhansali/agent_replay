"""In-device service for four or fewer waves, no access to old predictions."""
from ms import *
from lmcore import Reader,make_run,now,meta
import torch, argparse, reload


class Evaluator:
    def __init__(self,run,sid,setup,phase):
        self.root=run;self.sid=sid;self.records=[];self.files={};self.output={}
        task,model,seed=STREAMS[sid]
        self.cfg=setup
        assert digest(PREP)==setup['prep']
        self.d=taskdata(sid,'old')
        if phase=='validation':
            # New-language utility grades are separate from the paid audit.
            other=taskdata(sid,'new')
            for name in ('x','length','key','id','lang','truncated'):
                self.d[name]=np.concatenate([self.d[name],other[name]])
        self.actual=None
        self.source=trained(sid)
        self.proof=setup['trained'][str(sid)]
        assert digest(self.source/'complete.json')==self.proof['complete']
        assert self.source.name==self.proof['folder']
        self.r=Reader(model,seed,run,labels=options(model,task),target='all',rank=8,lr=1e-4)
        self.r.reset();self.r.net.eval()
        assert gpu(sid) in self.r.device.lower()
        assert self.r.ids==self.d['letters'].tolist()
        self.key=self.d['key']
        self.used=np.zeros((4,len(self.key)),bool)
        self.transition=[];self.waves=0

    def change(self,slot):
        if self.actual==slot:return
        start=now()
        snap=SNAPS[slot]
        assert digest(self.source/snap/'adapter/adapter_model.safetensors')==self.proof['snap'][snap]
        reload.restore(self.r,self.source/snap)
        self.r.net.eval()
        assert not any(v['slot']==slot for v in self.transition)
        self.transition.append(dict(slot=slot,name=snap,elapsed=now()-start))
        self.actual=slot
        print('checkpoint',self.transition[-1])

    @torch.inference_mode()
    def score(self,idx):
        assert len(idx)>0
        t=now()
        scores=np.empty((len(idx),len(self.r.ids)),np.float32)
        for k in range(0,len(idx),BLOCK):
            loc=idx[k:k+BLOCK]
            x=np.full((BLOCK,WIDTH),self.d['pad'],np.int32)
            y=np.zeros(BLOCK,np.int64)
            x[:len(loc)]=self.d['x'][loc]
            y[:len(loc)]=self.d['length'][loc]-1
            data=(torch.as_tensor(x,dtype=torch.long,device='cuda'),torch.as_tensor(y,device='cuda'),
                  int(self.d['length'][loc].sum()))
            scores[k:k+len(loc)]=self.r.logits(data)[:len(loc)].cpu().numpy()
            if (k+BLOCK)%8192==0:print('measured',k+BLOCK,len(idx),round(now()-t,2))
        elapsed=now()-t
        assert np.isfinite(scores).all()
        guessed=scores.argmax(-1)
        rows=((len(idx)+BLOCK-1)//BLOCK)*BLOCK
        values=dict(n=len(idx),slots=rows,padded=rows*WIDTH,tokens=int(self.d['length'][idx].sum()),
                    seconds=elapsed,ties=int(((scores==scores.max(axis=1,keepdims=True)).sum(1)>1).sum()))
        return scores,guessed,values

    def order(self,phase,idx,slots):
        self.waves+=1
        path=self.root/f'wave_{self.waves}.npz'
        with path.open('xb') as f:np.savez(f,idx=idx,slots=np.asarray(slots))
        self.files[path.name]=digest(path)
        print('ordered',self.waves,phase,slots,len(idx),row_hash(idx))

    def read(self,slot,idx,phase,anchor=None):
        assert idx.min()>=0 and idx.max()<len(self.key) and len(idx)==len(np.unique(idx))
        assert not self.used[slot,idx].any()
        self.change(slot)
        self.used[slot,idx]=True
        name='b'+str(len(self.records))
        scores,pred,v=self.score(idx)
        self.output.update({name+'_ix':idx,name+'_pred':pred,name+'_scores':scores})
        checks=[]
        def control(label,ids,expected):
            got,answer,stats=self.score(ids)
            self.output[name+'_'+label]=got
            checks.append(dict(kind=label,**stats,flips=int((answer!=expected.argmax(1)).sum()),
                 grades=int(np.sum((answer!=self.key[ids])!=(expected.argmax(1)!=self.key[ids]))),
                 diff=float(abs(got-expected).max())))
        k=np.arange(min(len(idx),BLOCK))[::-1]
        control('repeat',idx[k],scores[k])
        if anchor is not None and len(anchor[0]):control('cross',*anchor)
        rec=dict(key=name,wave=self.waves,phase=phase,slot=slot,model=SNAPS[slot],checks=checks,**v)
        self.records.append(rec)
        print('receipt',rec)
        # Deliver only the grades of selected positions to the planner.
        return pred!=self.key[idx]

    def paid(self,branch):
        gen=generator(self.sid,branch)
        try:
            req=next(gen)
            while True:
                idx=req.current if len(req.current) else req.previous
                slots=[branch] if len(req.current) else [2,3]
                self.order(req.phase,idx,slots)
                errs=[self.read(j,idx,req.phase) for j in slots]
                assert self.used.sum()<=N
                req=gen.send(errs[0] if len(slots)==1 else errs)
        except StopIteration as stop:
            r=stop.value
        assert isinstance(r,design.Estimate) and r.rounds==self.waves and r.cost==self.used.sum()
        return dict(rounds=r.rounds,cost=r.cost,H=r.H,L=r.L,c=r.c,h=r.h,C=r.C,j=r.j,
                    current=N-r.h,est=r.fractions.tolist(),found=r.successes.tolist(),total=r.total_errors)

    def validate(self,part):
        commit=load(COMMIT)
        assert commit['setup']==digest(SETUP) and digest(BASE/'paid.csv')==commit['paid']
        row=commit['requests'][str(self.sid)]
        request=restore(BASE/f'check_{self.sid}.npz',row['sha'])
        for slot in (2*part,2*part+1):
            prefix='s'+str(slot)
            ix=request[prefix]
            assert len(ix)==row['count'][slot]
            if len(ix):
                self.order('validate',ix,[slot])
                anchor=(request[prefix+'_anchor'],request[prefix+'_scores'])
                self.read(slot,ix,'validate',anchor)
        return None

    def finish(self,ans,signature,t0):
        path=self.root/'measured.npz'
        with path.open('xb') as f:np.savez(f,**self.output)
        assert self.r.counts['eval_padded']==sum(r['padded']+sum(z['padded'] for z in r['checks']) for r in self.records)
        for f in ['measured.npz','hashes.json','args.json','environment.json']:
            self.files[f]=digest(self.root/f)
        return stamp(self.root/'done.json',dict(signature=signature,records=self.records,
               ans=ans,files=self.files,transitions=self.transition,setup=self.r.setup,device=self.r.device,
               counts=self.r.counts,wall=now()-t0))


def run(a):
    t0=now()
    decisions()
    assert digest(snapshot(a.phase))==a.signature
    setup=load(SETUP)
    assert setup['decision']==digest(NOTE)
    for name,expected in setup['code'].items():assert digest(ROOT/'src'/name)==expected
    assert torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32=False
    run=make_run(worker(a.phase,a.sid,a.part),a,[ROOT/'src'/f for f in CODE]+[NOTE])
    service=Evaluator(run,a.sid,setup,a.phase)
    if a.phase=='paid':ans=service.paid(a.part)
    else:ans=service.validate(a.part)
    print(service.finish(ans,a.signature,t0))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=PHASES)
    p.add_argument('sid',type=int,choices=range(len(STREAMS)))
    p.add_argument('part',type=int,choices=[0,1])
    p.add_argument('signature')
    run(p.parse_args())
