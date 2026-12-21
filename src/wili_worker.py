"""Offline evaluation and tariff calibration. No test answer keys."""
from wili import *
from lmcore import make_run,meta,seed_all,now
import torch,transformers
from transformers import AutoModelForCausalLM
import argparse,platform,gc


class Engine:
    def __init__(self,side,z,seal):
        self.side=side;self.name=MODELS[side]
        path=ROOT/'models'/self.name
        manifest=ROOT/'env'/(self.name+'.json')
        assert digest(manifest)==seal['models'][self.name]
        self.man=load(manifest)
        for f,h in self.man['files'].items():
            assert (path/f).stat().st_size==h['bytes']
        self.z=z
        t=now()
        print('loading',self.name,torch.cuda.get_device_name(),flush=True)
        self.model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,use_safetensors=True,weights_only=True,attn_implementation='sdpa').to('cuda').eval()
        assert self.model.lm_head.bias is None and self.model.config.model_type=='olmo2'
        self.weight=self.model.lm_head.weight.detach().float().contiguous()
        self.pos=torch.arange(BLOCK,device='cuda')
        self.answers=torch.as_tensor(z['letters'],device='cuda')
        self.setup=now()-t
        print('loaded',round(self.setup,3),flush=True)

    def predict(self,idx):
        t=now()
        N0=len(idx);assert N0>0
        logits=np.empty((N0,len(LETTERS)),dtype=np.float32)
        for k in range(0,N0,BLOCK):
            indices=idx[k:k+BLOCK]
            x=np.zeros((BLOCK,WIDTH),np.int32)
            v=np.zeros(BLOCK,dtype=np.int64)
            x[:len(indices)]=self.z['x'][indices]
            v[:len(indices)]=self.z['length'][indices]-1
            features=self.model.model(input_ids=torch.as_tensor(x,dtype=torch.long,device='cuda'),
                          use_cache=False).last_hidden_state
            y=features[self.pos,torch.as_tensor(v,device='cuda')].float()@self.weight.T
            score=y[:,self.answers]
            logits[k:k+len(indices)]=score[:len(indices)].cpu().numpy()
            if (k+BLOCK)//8192!=k//8192:print('rows',k+len(indices),N0,round(now()-t,2))
        elapsed=now()-t
        assert np.isfinite(logits).all()
        mask=np.arange(len(LETTERS))[None,:]<self.z['choices'][idx,None]
        values=np.where(mask,logits,-np.inf)
        pred=np.argmax(values,axis=1)
        ties=int(np.count_nonzero(np.sum(values==values.max(axis=1,keepdims=True),axis=1)>1))
        used=((N0+BLOCK-1)//BLOCK)*BLOCK
        stats=dict(n=N0,slots=used,padded=used*WIDTH,tokens=int(self.z['length'][idx].sum()),seconds=elapsed,ties=ties)
        return dict(idx=idx,logits=logits,pred=pred),stats


def calibration(root,z,seal,part):
    assert 0<=part<4
    dev='h200' if part%2 else 'h100'
    assert dev in torch.cuda.get_device_name().lower()
    ix=np.arange(TOTAL,TOTAL+CAL,dtype=int)
    notes=[];files={};data_out={}
    for side in ([0,1,2] if part<2 else [2,1,0]):
        engine=Engine(side,z,seal)
        warm,wstats=engine.predict(ix[:BLOCK*2])
        sample=[];records=[]
        for trial in range(4):
            v,r=engine.predict(ix)
            sample.append(v)
            records.append(dict(side=side,trial=trial,**r))
        data_out['logits'+str(side)]=np.stack([t['logits'] for t in sample])
        data_out['pred'+str(side)]=np.stack([t['pred'] for t in sample])
        d=float(np.max(np.abs(data_out['logits'+str(side)]-sample[0]['logits'])))
        flip=int(np.count_nonzero(data_out['pred'+str(side)]!=sample[0]['pred']))
        example=dict(side=side,model=engine.name,load=engine.setup,warm=wstats,records=records,
              seconds=float(np.median([r['seconds'] for r in records])),maxdiff=d,changes=flip)
        notes.append(example)
        print('timings',example)
        del engine
        gc.collect()
        torch.cuda.empty_cache()
    p=root/'cal.npz'
    with p.open('xb') as f:np.savez(f,idx=ix,**data_out)
    files[p.name]=digest(p)
    return notes,files


def purchase(root,z,seal,a,plan):
    side=a.side
    assert 1<=a.wave<=5 and 0<=side<=2 and 0<=a.part<=3
    src=prefix(a.wave).with_suffix('.npz')
    keys=restore(src,plan['file'])
    tag=f's{side}_p{a.part}'
    ix=keys[tag]
    assert len(ix)==plan['count'][tag] and 0<=min(ix)<=max(ix)<TOTAL
    assert len(set(ix.tolist()))==len(ix)
    print('request',tag,len(ix),np_key(ix))
    engine=Engine(side,z,seal)
    # Unscored cross-phase controls receive no special cache treatment.
    cross=keys[tag+'_anchor']
    db={};controls=[]
    def check(ids,expected,answers,source):
        test,r=engine.predict(ids)
        db[source+'_logits']=test['logits'];db[source+'_pred']=test['pred'];db[source+'_ix']=ids
        controls.append(dict(**r,maxdiff=float(np.max(np.abs(test['logits']-expected))),
                             changes=int(np.sum(test['pred']!=answers)),source=source))
        print(controls[-1])
    if len(cross):check(cross,keys[tag+'_logits'],keys[tag+'_pred'],'anchor')
    out,info=engine.predict(ix)
    ctrl=np.arange(min(BLOCK,len(ix)))[::-1]
    check(ix[ctrl],out['logits'][ctrl],out['pred'][ctrl],'repeat')
    p=root/'measured.npz'
    with p.open('xb') as f:np.savez(f,**out,**db)
    note=dict(side=side,model=engine.name,load=engine.setup,controls=controls,**info)
    print('measured',note)
    return [note],{p.name:digest(p)}


@torch.inference_mode()
def main(a):
    t0=now()
    seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_bf16_supported() and digest(ref(a.wave))==a.signature
    seal=load(SEAL)
    assert seal['decision']==digest(NOTE) and seal['tokens']==digest(BASE/'tokens.json')
    for f,h in seal['code'].items():assert digest(ROOT/'src'/f)==h
    plan=load(ref(a.wave))
    if a.wave:
        assert plan['seal']==digest(SEAL) and plan['launch']==digest(LAUNCH)
        if a.wave==5:assert plan['estimates']==digest(BASE/'estimates.csv')
    info,z=data()
    env=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             transformers=transformers.__version__,numpy=np.__version__,python=platform.python_version())
    run=make_run(worker(a.wave,a.side,a.part),a,[ROOT/'src'/f for f in CODE]+[NOTE])
    meta(run/'environment.json',env)
    torch.cuda.reset_peak_memory_stats()
    if not a.wave:
        assert a.side==-1
        summary,files=calibration(run,z,seal,a.part)
    else:
        summary,files=purchase(run,z,seal,a,plan)
    files.update({f:digest(run/f) for f in ('args.json','environment.json','hashes.json')})
    print(stamp(run/'done.json',dict(records=summary,files=files,signature=a.signature,device=env['device'],
        wall=now()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('wave','side','part'):p.add_argument(k,type=int)
    p.add_argument('signature')
    main(p.parse_args())
