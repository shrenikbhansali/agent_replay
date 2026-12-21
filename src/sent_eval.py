"""A GPU job executes only one frozen list. Model workers never open target labels."""
from sent import *
import sent
from lmcore import now,make_run,meta,seed_all
import argparse,platform
import torch
import transformers
from transformers import AutoModelForCausalLM


@torch.inference_mode()
def work(args):
    seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    t0=now()
    stage,name=args.stage,args.model
    fam,side=identify(name)
    task=DEST/(stage+'.json')
    assert digest(task)==args.signature
    request=load(task)
    assert request['stage']==stage and request['plan']==digest(PLAN)
    assert request['policy']==digest(sent.__file__)
    if stage=='verify':assert digest(DEST/'commit.json')==request['commit']
    ids=restore(DEST/(stage+'.npz'),request['file'])[name]
    assert len(ids)>0 and np.array_equal(np.unique(ids),ids)
    key=TOKENS[fam]
    stampfile=DEST/(key+'.json')
    assert digest(stampfile)==request['tokens'][key]
    info=load(stampfile)
    path=ROOT/'models'/name
    model_info=load(ROOT/'env'/f'{name}.json')
    for fn,v in model_info['files'].items():assert (path/fn).stat().st_size==v['bytes']
    for fn,h in info['files'].items():assert model_info['files'][fn]['sha256']==h
    assert name in info['names']
    buf=restore(DEST/(key+'.npz'),info['file'])
    letters=buf['letters'];lens=buf['lens'];tokens=buf['tokens']
    assert ids.min()>=0 and ids.max()<len(lens) and len(letters)==2
    assert lens.min()>0 and lens.max()<=512
    run=make_run(f'sent_{stage}_{name}',args,[__file__,sent.__file__,PLAN,ROOT/'src/sent_tokens.py'])
    print('stage',stage,'name',name,'output',run.name,'cases',len(ids),'tokens',lens[ids].sum(),flush=True)
    meta(run/'environment.json',dict(name=name,family=fam,side=side,model=model_info,tokens=info,args=vars(args),
         torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
         python=platform.python_version(),gpu=torch.cuda.get_device_name(),numpy=np.__version__))
    t1=now()
    model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
              weights_only=True,dtype=torch.bfloat16,use_safetensors=name in ('zs','zd'),
              attn_implementation='sdpa').to('cuda').eval()
    model.config.use_cache=False
    assert model.lm_head.bias is None
    w=model.lm_head.weight.detach().float().contiguous()
    ls=torch.as_tensor(letters,dtype=torch.long,device='cuda')
    assert int(letters.max())<len(w)
    torch.cuda.reset_peak_memory_stats()
    t2=now()
    print(torch.cuda.get_device_name(),'load time',t2-t1)
    outputs=np.empty((len(ids),2),np.float32)
    mass=np.empty(len(ids),np.float32)
    full=np.empty(len(ids),np.int32)
    widths=np.maximum(2,(lens[ids]+63)//64)*64
    def score(ix,W,batch):
        # All inputs are right-padded. No masked token can affect the last real
        # token of a causal decoder. Dummy rows are all zeros, with no test text.
        matrix=np.zeros((batch,W),np.int64)
        n=len(ix)
        rows=ids[ix]
        assert 0<n<=batch and max(lens[rows])<=W
        m=min(tokens.shape[1],W)
        matrix[:n,:m]=tokens[rows,:m]
        positions=np.zeros(batch,dtype=np.int64)
        positions[:n]=lens[rows]-1
        h=model.model(input_ids=torch.as_tensor(matrix,device='cuda'),use_cache=False).last_hidden_state
        y=h[torch.arange(batch,device='cuda'),torch.as_tensor(positions,device='cuda')].float()@w.T
        z=y[:,ls]
        return (z[:n].cpu().numpy(),y.argmax(-1)[:n].cpu().numpy(),
                (torch.logsumexp(z,-1)-torch.logsumexp(y,-1))[:n].cpu().numpy())
    used=pad=slots=ctrl=ctrlpad=ctrl_tokens=0
    diff=0.;flips=0
    for width in sorted(set(widths.tolist())):
        batch=min(128,24576//width)
        group=np.flatnonzero(widths==width)
        for offset in range(0,len(group),batch):
            ix=group[offset:offset+batch]
            z,y,q=score(ix,width,batch)
            outputs[ix]=z;full[ix]=y;mass[ix]=q
            if not offset:
                n=min(16,len(ix))
                replay=ix[:n][::-1]
                a,b,c=score(replay,width,batch)
                diff=max(diff,float(abs(outputs[replay]-a).max()))
                flips+=int(sum(outputs[replay].argmax(1)!=a.argmax(1)))
                assert np.array_equal(full[replay],b) and np.isfinite(c).all()
                ctrl+=n;ctrlpad+=batch*width;ctrl_tokens+=int(lens[ids[replay]].sum())
                assert diff==0 and flips==0,(name,stage,width,diff,flips)
            used+=len(ix);pad+=width*batch;slots+=batch
            if used//10000!=(used-len(ix))//10000:print('done',used,'of',len(ids),'sec',round(now()-t2,2))
        print('width',width,'batch',batch,'rows',len(group),'total',used,'control diff',diff)
    t3=now()
    assert used==len(ids) and np.isfinite(outputs).all() and np.isfinite(mass).all() and mass.max()<1e-4
    pred=outputs.argmax(1).astype(np.int8)
    file=run/'pred.npz'
    np.savez(file,idx=ids,pred=pred,logits=outputs,full=full,log_mass=mass)
    result=dict(signature=args.signature,stage=stage,model=name,n=used,tokens=int(lens[ids].sum()),
                padded=pad,slots=slots,control=ctrl,control_padded=ctrlpad,control_tokens=ctrl_tokens,
                max_error=diff,flips=flips,ties=int(sum(outputs[:,0]==outputs[:,1])),file=digest(file),
                gpu=torch.cuda.get_device_name(),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                prepare_s=t1-t0,load_s=t2-t1,score_s=t3-t2,total_s=now()-t0)
    print(result)
    stamp(run/'done.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    p.add_argument('model',choices=[name for pair in FAMILIES.values() for name in pair])
    p.add_argument('signature')
    work(p.parse_args())
