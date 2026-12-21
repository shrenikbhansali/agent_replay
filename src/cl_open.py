"""LoRA training for whole names or calls. Full lexical softmax without vocabulary constraints."""
from lmcore import Reader,ROOT,meta,sha,now
from cl_delta import fp
import numpy as np
import torch, json
import torch.nn.functional as F

def init_lm(model,seed,out,choices=(' N',' D',' E',' F',' G'),**opts):
    r=Reader(model,seed,out,labels=choices,target='all',rank=8,lr=1e-4,**opts)
    r.full_weight=r.net.get_output_embeddings().weight.detach()
    assert not r.full_weight.requires_grad and r.net.get_output_embeddings().bias is None
    assert r.tok.eos_token_id==r.net.config.eos_token_id
    path=out/'environment.json';env=json.loads(path.read_text())
    env['readout']='Unrestricted full frozen output matrix on all response tokens including EOS. Native BF16 unembedding, log-softmax in FP32. Small choice set only for optional index prediction.'
    meta(path,env)
    return r

def encode(r,text):
    return r.tok(text,add_special_tokens=False,return_attention_mask=False).input_ids
class Packed:
    """Score the token after each row of the sparse index. All padding is causal right padding."""
    def __init__(self,r,prompts,answers,batch):
        assert len(prompts)==len(answers)and len(prompts)%batch==0
        pre=encode(r,prompts)
        target=encode(r,[' '+y for y in answers])
        assert all(pre)and all(target)
        check=encode(r,[x+' '+y for x,y in zip(prompts,answers)])
        self.data=[]
        self.size=len(prompts)
        self.real=self.padded=self.scored=0
        self.longest=self.maxout=0
        self.fp=fp([pre,target])
        for j in range(0,self.size,batch):
            inputs=[];first=[];label=[];idx=[];lens=[]
            for i in range(batch):
                a,b=pre[i+j],target[i+j]
                assert a+b==check[i+j],(prompts[i+j][-42:],answers[i+j],a[-4:],b,check[i+j][-12:])
                assert r.tok.eos_token_id not in a+b
                inputs.append(a+b)
                first.append(len(a))
                idx.extend((i,len(a)-1+k)for k in range(len(b)+1))
                label+=b+[r.tok.eos_token_id]
                lens.append(len(b)+1)
            w=max(map(len,inputs));w=8*((w+7)//8)
            assert w<=r.net.config.max_position_embeddings
            x=np.full((batch,w),r.tok.pad_token_id,dtype=np.int64)
            for i,t in enumerate(inputs):x[i,:len(t)]=t
            def tensor(z):return torch.tensor(z,device='cuda',dtype=torch.long)
            y,z=zip(*idx)
            real=sum(map(len,inputs))
            self.data.append((tensor(x),tensor(y),tensor(z),tensor(label),tensor(lens),real,tensor(first)))
            self.real+=real;self.padded+=x.size;self.scored+=len(label)
            self.longest=max(self.longest,w);self.maxout=max(self.maxout,max(lens))
    def describe(self):
        return dict(rows=self.size,batches=len(self.data),tokens=self.real,pad=self.padded,scored=self.scored,max_length=self.longest,max_target=self.maxout,encoded=self.fp)

def causal(r,batch,part='train',prefix=None):
    x,y,z,target,lens,n,first=batch
    r.counts[part]+=n;r.counts[part+'_padded']+=x.numel()
    if prefix is not None:r._write_mask=(torch.arange(x.shape[-1],device=x.device)[None,:]>prefix[:,None]).unsqueeze(-1)
    h=r.decoder(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
    selected=h[y,z]
    probs=F.linear(selected,r.full_weight).float()
    ce=F.cross_entropy(probs,target,reduction='none')
    nll=torch.zeros(len(x),device=ce.device,dtype=ce.dtype).scatter_add_(0,y,ce)
    if prefix is not None:
        logits=F.linear(h[torch.arange(len(x),device=h.device),prefix].float(),r.weights)
        return nll,lens,logits
    return nll/lens,probs

@torch.no_grad()
def check_lm(r,batch):
    r.net.eval()
    x,y,z,target,lens,n,first=batch
    official=r.net(input_ids=x,use_cache=False).logits[y,z].float()
    raw=F.cross_entropy(official,target,reduction='none')
    row=torch.stack([raw[y==j].mean()for j in range(len(x))])
    ce,fast=causal(r,batch,'eval')
    err=float((official-fast).abs().max())
    c_err=float((ce-row).abs().max())
    print('check response logits, mean NLL',err,c_err,flush=True)
    assert err<.3 and c_err<.15 and torch.isfinite(row).all()
    return dict(logits=err,loss=c_err,initial=ce.cpu().tolist())

def train_step(r,closure):
    r.net.train()
    r.opt.zero_grad(set_to_none=True)
    loss=closure()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
    r.opt.step()
    r.counts['steps']+=1
    return torch.stack((loss.detach(),norm.detach()))

@torch.inference_mode()
def decode(r,texts,batch=50,limit=20,gate=None):
    r.net.eval()
    words=[];tokens=[];latent=[]
    prompts=encode(r,texts)
    n_forced=generated=uncut=0
    for j in range(0,len(prompts),batch):
        src=prompts[j:j+batch];w=max(map(len,src));k=len(src)
        assert w+limit<=r.net.config.max_position_embeddings
        x=np.full((k,w),r.tok.pad_token_id,dtype=np.int64);mask=np.zeros_like(x)
        for i,t in enumerate(src):x[i,-len(t):]=t;mask[i,-len(t):]=1
        X,M=[torch.tensor(t,device='cuda')for t in (x,mask)]
        # No stopping criteria based on gold length. Generation uses the native model cache.
        if gate is not None:latent.extend(gate(r,j,X,M))
        ids=r.net.generate(input_ids=X,attention_mask=M,do_sample=False,num_beams=1,use_cache=True,
            max_new_tokens=limit,pad_token_id=r.tok.pad_token_id,eos_token_id=r.tok.eos_token_id,
            return_dict_in_generate=False)
        out=ids[:,w:].cpu().tolist()
        r.counts['eval_padded']+=k*(w+max(0,len(out[0])-1))
        r.counts['eval']+=int(mask.sum())
        for v in out:
            if r.tok.eos_token_id in v:
                end=v.index(r.tok.eos_token_id)
                s=v[:end];generated+=end+1
                r.counts['eval']+=len(s)
            else:
                s=v;generated+=len(s);n_forced+=1
                r.counts['eval']+=len(s)-1
            # Preserve unexpected special outputs. Only the delimiter EOS is removed.
            ans=r.tok.decode(s,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            words.append(ans);tokens.append(v);uncut+=len(v)
    return dict(words=words,ids=tokens,latent=latent),dict(rows=len(texts),batch=batch,limit=limit,
        truncated=n_forced,generated=generated,padded=uncut,input=sum(map(len,prompts)),fp=fp(prompts))
