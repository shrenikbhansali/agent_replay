"""Study 52. Blind GPU execution for a single frozen, hash-linked request list."""
from lmcore import ROOT,now,make_run,meta,sha,seed_all
import pros_paths as pp
import json
import argparse
import numpy as np
import platform
import transformers
from transformers import AutoModelForCausalLM
import torch


def read(p):return json.loads(p.read_text())


@torch.inference_mode()
def run(a):
    seed_all(pp.SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    stage,name=a.stage,a.model
    t0=now()
    family,side=pp.identify(name)
    dest=pp.DEST
    path,link=pp.assets(stage)
    assert sha(link)==a.request
    commit=read(link)
    assert commit['stage']==stage and sha(path)==commit['files'][path.name]
    start=dest/'first.json'
    first_sha=sha(start)
    if stage!='first':assert commit['first']==first_sha
    first=read(start)
    info=read(ROOT/'env'/f'{name}.json')
    for file,v in info['files'].items():assert (ROOT/'models'/name/file).stat().st_size==v['bytes']
    key=pp.TOKENS[family]
    for file,v in first['meta'][key]['files'].items():
        assert info['files'][file]['sha256']==v
    token_file=dest/(key+'_prompts.npz')
    assert sha(token_file)==first['files'][token_file.name]
    with np.load(path) as z:ids=z[name]
    with np.load(token_file) as z:
        lens=z['lengths'].astype(int);tokens=z['tokens'];letters=z['letters'];nc=z['nopt']
    assert np.array_equal(ids,np.unique(ids)) and len(ids)>0 and ids[0]>=0 and ids[-1]<len(lens)
    assert lens.max()<=4096 and np.all((nc>=2)&(nc<=len(letters)))
    offset=np.cumsum(lens)-lens
    assert offset[-1]+lens[-1]==len(tokens)
    out=make_run(f'pros_{stage}_{name}',a,[__file__,pp.__file__])
    print('output',out,stage,name,'cases',len(ids),'tokens',lens[ids].sum())
    cap=24576
    batches=[]
    buf=[]
    for j in np.argsort(lens[ids],kind='stable'):
        if buf and ((len(buf)+1)*lens[ids[j]]>cap or len(buf)>=192):batches.append(np.asarray(buf));buf=[]
        buf.append(j)
    if buf:batches.append(np.asarray(buf))
    t1=now()
    model=AutoModelForCausalLM.from_pretrained(str(ROOT/'models'/name),local_files_only=True,trust_remote_code=False,
         weights_only=True,dtype=torch.bfloat16,use_safetensors=name in ('zs','zd'),attn_implementation='sdpa').to('cuda').eval()
    model.config.use_cache=False
    assert model.lm_head.bias is None
    weight=model.lm_head.weight.detach().float().contiguous()
    assert int(letters.max())<len(weight)
    letter_id=torch.as_tensor(letters,dtype=torch.long,device='cuda')
    gpu=torch.cuda.get_device_name()
    meta(out/'environment.json',dict(model=info,first_sha=first_sha,tokens=first['meta'][key],family=family,side=side,
        stage=stage,request_sha=a.request,input_sha=commit['files'][path.name],torch=torch.__version__,transformers=transformers.__version__,
        python=platform.python_version(),numpy=np.__version__,gpu=gpu,seed=pp.SEED,cuda=torch.version.cuda,
        body='bf16 sdpa eval',head='float32 full vocabulary',ties='earlier displayed option',vocab_size=len(weight)))
    t2=now()
    print('device',gpu,'load time',t2-t1,'batches',len(batches))
    logits=np.empty((len(ids),len(letters)),np.float32)
    top=np.empty(len(ids),np.int32)
    mass=np.empty(len(ids),np.float32)
    torch.cuda.reset_peak_memory_stats()
    def score(b,pad=0):
        selected=ids[b]
        lengths=lens[selected]
        t=np.zeros((len(b),int(lengths.max())+pad),dtype=np.int64)
        for j,k in enumerate(selected):
            t[j,:lens[k]]=tokens[offset[k]:offset[k]+lens[k]]
        h=model.model(input_ids=torch.as_tensor(t,device='cuda'),use_cache=False).last_hidden_state
        u=torch.arange(len(b),device='cuda')
        idx=torch.as_tensor(lengths,device='cuda')-1
        scores=h[u,idx].float()@weight.T
        z=scores[:,letter_id]
        valid=torch.arange(len(letters),device='cuda')[None]<torch.as_tensor(nc[selected],device='cuda')[:,None]
        logsum=torch.logsumexp(z.masked_fill(~valid,-float('inf')),-1)-torch.logsumexp(scores,-1)
        return [x.cpu().numpy() for x in (z,scores.argmax(-1),logsum)]
    for j,b in enumerate(batches):
        z,f,m=score(b)
        if j==0:
            again=score(b);different=score(b,7)
            diff=max(np.max(np.abs(v-r)) for v,r in zip([z,f,m],again))
            assert diff==0
            delta=np.max(np.abs(z-different[0]))
            mask=(np.arange(len(letters))[None,:]<nc[ids[b],None])
            flips=np.sum(np.argmax(np.where(mask,z,-np.inf),-1)!=np.argmax(np.where(mask,different[0],-np.inf),-1))
            print('check replay & extra padding',diff,delta,flips)
        logits[b]=z;top[b]=f;mass[b]=m
        if (j+1)%50==0 or j+1==len(batches):print('batch',j+1,'of',len(batches),'seconds',round(now()-t2,3))
    t3=now()
    assert np.isfinite(logits).all() and np.isfinite(mass).all() and mass.max()<1e-4
    mask=np.arange(len(letters))[None,:]<nc[ids,None]
    bval=np.where(mask,logits,-np.inf)
    pred=np.argmax(bval,axis=1).astype(np.int8)
    margin=-np.diff(np.sort(bval,axis=1)[:,::-1][:,:2],axis=1).ravel()
    output=out/'pred.npz'
    np.savez_compressed(output,idx=ids,logits=logits,pred=pred,margin=margin,full_top=top,log_valid=mass)
    elapsed=now()-t0
    info=dict(n=len(ids),tokens=int(lens[ids].sum()),padded=sum(int(len(q)*lens[ids[q]].max()) for q in batches),
        control_tokens=int(2*lens[ids[batches[0]]].sum()),replay_n=len(batches[0]),replay_max=float(diff),
        extra_pad_max=float(delta),extra_pad_flips=int(flips),ties=int(np.sum(margin==0)),
        log_mass=float(mass.mean()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
        prepare_s=t1-t0,load_s=t2-t1,score_s=t3-t2,total_s=elapsed,sha256=sha(output))
    print(info)
    meta(out/'done.json',info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=pp.STAGES)
    p.add_argument('model',choices=[s for pair in pp.FAMILIES.values() for s in pair])
    p.add_argument('request')
    run(p.parse_args())
