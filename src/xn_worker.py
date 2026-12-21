"""Offline OLMo 2 reader for study 107. Run a single precommitted arm or
the withheld validation request for a single checkpoint after commitment."""
import argparse,gc,platform,os
import torch,transformers
from transformers import AutoModelForCausalLM
from lmcore import now,make_run,seed_all
from xn import *
from xn_method import masks


class Engine:
    def __init__(self,sid,cfg):
        self.cfg=cfg
        self.size,self.task=STREAMS[sid]
        self.z=inputs(self.task)
        self.loaded=None
        self.history=[]

    def use(self,slot):
        if self.loaded==slot:return
        t=now()
        if self.loaded is not None:
            assert self.loaded<slot
            del self.net,self.w
            gc.collect()
            torch.cuda.empty_cache()
        name=names(self.size)[slot]
        man=ROOT/'env'/(name+'.json')
        assert self.cfg['models'][name]==digest(man)
        here=ROOT/'models'/name
        manifest=load(man)
        for file,r in manifest['files'].items():assert (here/file).stat().st_size==r['bytes']
        print('loading',name,flush=True)
        self.net=AutoModelForCausalLM.from_pretrained(str(here),local_files_only=True,trust_remote_code=False,
            weights_only=True,use_safetensors=any(k.endswith('.safetensors') for k in manifest['files']),
            dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
        self.net.config.use_cache=False
        assert self.net.lm_head.bias is None
        ii=torch.as_tensor(self.z['letters'],device='cuda',dtype=torch.long)
        self.w=torch.index_select(self.net.lm_head.weight.detach(),0,ii).to(torch.float32).T.contiguous()
        self.loaded=slot
        self.history.append(dict(slot=slot,model=name,elapsed=now()-t))
        print(self.history[-1])

    @torch.inference_mode()
    def measure(self,idx):
        t=now();lens=self.z['lens']
        scores=np.empty((len(idx),len(self.z['letters'])),np.float32)
        for j in range(0,len(idx),BATCH):
            ii=idx[j:j+BATCH]
            x=np.zeros((BATCH,WIDTH),np.int64)
            x[:len(ii)]=self.z['x'][ii]
            y=np.zeros(BATCH,np.int64)
            y[:len(ii)]=lens[ii]-1
            z=self.net.model(input_ids=torch.as_tensor(x,device='cuda'),use_cache=False).last_hidden_state
            h=z[torch.arange(BATCH,device='cuda'),torch.as_tensor(y,device='cuda')].float()
            scores[j:j+len(ii)]=(h@self.w)[:len(ii)].cpu().numpy()
            if j and j%8192==0:print('reading',self.loaded,j,len(idx),round(now()-t,2))
        elapsed=now()-t
        assert np.isfinite(scores).all()
        slots=(len(idx)+BATCH-1)//BATCH*BATCH
        detail=dict(n=len(idx),slots=slots,padded=slots*WIDTH,tokens=int(lens[idx].sum()),
                    ties=int(((scores==scores.max(1,keepdims=True)).sum(1)>1).sum()),seconds=elapsed)
        return scores,detail


class Service:
    def __init__(self,run,sid,cfg):
        self.run=run;self.sid=sid
        self.used=np.zeros((3,N),bool)
        self.files={};self.values={};self.blocks=[];self.waves=[]
        self.cfg=cfg
        self.reader=Engine(sid,cfg)
        self.key=labels(STREAMS[sid][1])
        self.prev=None

    def record(self,phase,requests):
        # Freeze both sets of rows and both predecessor masks before
        # any reply in this wave, including the mixed last wave.
        slotids={}
        for slot,ix in requests:
            if not len(ix):continue
            assert 0<=ix.min() and ix.max()<N and ix.ndim==1
            assert len(ix)==len(np.unique(ix)) and not np.any(self.used[slot,ix])
            self.used[slot,ix]=True
            slotids['s'+str(slot)]=np.asarray(ix,dtype=np.int64)
        assert slotids and int(self.used.sum())<=N
        name=f'wave_{len(self.waves)+1}.npz'
        self.files[name]=save(self.run/name,**slotids)
        self.waves.append(dict(phase=phase,name=name,indices={k:order_hash(v) for k,v in slotids.items()}))
        print('committed',self.waves[-1])

    def one(self,slot,idx,anchor=None):
        if not len(idx):return np.empty(0,bool)
        self.reader.use(slot)
        key=f'v{len(self.blocks)}_'
        scores,av=self.reader.measure(idx)
        pred=scores.argmax(1)
        self.values.update({key+'idx':idx,key+'score':scores,key+'pred':pred})
        av.update(slot=slot,wave=len(self.waves),key=key,phase=self.waves[-1]['phase'],checks=[])
        def check(kind,ids,expected):
            data,detail=self.reader.measure(ids)
            detail.update(kind=kind,flips=int((data.argmax(1)!=expected.argmax(1)).sum()),
                          grades=int(((data.argmax(1)!=self.key[ids])!=(expected.argmax(1)!=self.key[ids])).sum()),
                          maxdiff=float(abs(data-expected).max()))
            self.values[key+kind]=data
            av['checks'].append(detail)
        if not any(row['slot']==slot for row in self.blocks):
            keep=np.arange(min(BATCH,len(idx)))[::-1]
            check('repeat',idx[keep],scores[keep])
        if anchor is not None and len(anchor[0]):check('anchor',*anchor)
        self.blocks.append(av)
        print('receipt',av)
        return pred!=self.key[idx]

    def acquire(self,request):
        idx,check=request.current,request.previous
        self.record(request.phase,[(0,idx),(1,check),(2,check)])
        return self.one(0,idx),np.stack([self.one(j,check) for j in (1,2)])

    def validate(self,slot):
        state=load(COMMIT)
        assert state['launch']==digest(SETUP) and state['paid']==digest(REPORT/'paid.csv')
        plan=state['validation'][f'{self.sid}_{slot}']
        values=restore(validation(self.sid,slot),plan['file'])
        idx=values['idx']
        assert len(idx)==plan['n'] and len(idx)
        self.record('validation',[(slot,idx)])
        self.one(slot,idx,(values['anchor'],values['scores']))

    def close(self,args,result,t0):
        self.files['data.npz']=save(self.run/'data.npz',**self.values)
        for f in ('args.json','hashes.json'):self.files[f]=digest(self.run/f)
        return stamp(self.run/'done.json',dict(files=self.files,waves=self.waves,blocks=self.blocks,
              ans=result,loads=self.reader.history,device=torch.cuda.get_device_name(),peak=int(torch.cuda.max_memory_allocated()),
              job=os.environ['SLURM_JOB_ID'],wall=now()-t0,version=dict(torch=str(torch.__version__),
              transformers=transformers.__version__,python=platform.python_version(),cuda=torch.version.cuda),
              launch=digest(SETUP),signature=args.signature,phase=args.phase,sid=args.sid,part=args.part))


def run(a):
    t=now()
    check_plan()
    seed_all(SEED)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32=False
    assert gpu(a.sid) in torch.cuda.get_device_name().lower()
    assert digest(sign(a.phase))==a.signature
    cfg=load(SETUP)
    assert cfg['plan']==digest(PLAN) and cfg['prep']==digest(PREP)
    for name in CODE:assert cfg['code'][name]==digest(ROOT/'src'/name)
    path=make_run(label(a.phase,a.sid,a.part),a,[ROOT/'src'/x for x in CODE if x!='lmcore.py']+[PLAN])
    torch.cuda.reset_peak_memory_stats()
    service=Service(path,a.sid,cfg)
    if a.phase=='paid':
        response=masks(a.sid,a.part,service.acquire)
        assert response['cost']==int(service.used.sum()) and response['waves']==len(service.waves)
        print('completed',a.sid,a.part,response['cost'],response['waves'])
    else:
        service.validate(a.part);response=None
    print(service.close(a,response,t))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=PHASES)
    p.add_argument('sid',type=int,choices=range(len(STREAMS)))
    p.add_argument('part',type=int,choices=range(len(ARMS)))
    p.add_argument('signature')
    run(p.parse_args())
