"""Shared-uniform autoregressive sampling with optional grammar masks. Public cases only."""
from pathlib import Path
import os,hashlib,sys,json
import numpy as np
import torch
from sql_write import pack,batches
from lmcore import now
from schema461 import model,matcher,LLExecutor,R
from llguidance.torch import fill_next_token_bitmask_par,consume_token_par

def stream(key,steps):
    seed=int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:16],'little')
    return np.random.Generator(np.random.PCG64(seed)).random(steps)
def unit():
    assert np.array_equal(stream('v',10),stream('v',12)[:10])
    assert not np.array_equal(stream('v',10),stream('u',10))
class Processor:
    def __init__(self,uniforms,eos,matchers,executor,vocab):
        self.matchers=matchers;self.executor=executor;self.eos=eos
        self.i=0;self.vocab=vocab
        self.u=None if uniforms is None else torch.tensor(uniforms,device='cuda',dtype=torch.float64)
        self.forced=[]
        if self.matchers is not None:
            n=len(matchers);words=(vocab+31)//32
            self.bits=torch.empty((n,words),dtype=torch.int32)
            self.offsets=torch.arange(32,dtype=torch.int32,device='cuda')
            self.active=list(range(n))
    def __call__(self,input_ids,scores):
        assert scores.shape[1]==self.vocab
        if self.matchers is not None:
            if self.i:
                tokens=input_ids[:,-1].tolist()
                consume=[(self.matchers[j],tokens[j]) for j in self.active]
                ok=consume_token_par(self.executor,consume)
                if not all(ok):
                    raise RuntimeError([(tokens[j],self.matchers[j].get_error())for j,x in zip(self.active,ok) if not x])
                self.active=[j for j in self.active if tokens[j]!=self.eos]
            self.bits.fill_(-1)
            if self.active:
                fill_next_token_bitmask_par(self.executor,[(self.matchers[j],j)for j in self.active],self.bits)
            mask=((self.bits.to('cuda')[:,:,None]>>self.offsets)&1).view(len(scores),-1)[:,:self.vocab].bool()
            self.forced.append(~mask.gather(1,scores.argmax(1,keepdim=True)))
            scores=scores.masked_fill(~mask,float('-inf'))
        if self.u is not None:
            # Double accumulation avoids silently assigning rounding mass to the padded vocabulary.
            z=torch.softmax(scores.float()/.7,dim=-1).cumsum(dim=-1,dtype=torch.float64)
            cuts=self.u[:,self.i,None]*z[:,-1:]
            y=torch.searchsorted(z,cuts.contiguous(),right=True)
            scores=torch.full_like(scores,float('-inf')).scatter_(1,y,0.)
        self.i+=1
        return scores
def initialize(r,fields,dbs):
    tok=r.tok;vocab=r.net.config.vocab_size
    w=model(tok,vocab)
    m={db:matcher(w,fields[db])for db in sorted(set(dbs))}
    return m,LLExecutor(3)
@torch.inference_mode()
def decode(r,items,path,dbs,grammar,streams,batch=48,budget=25000,limit=160):
    from transformers import LogitsProcessorList
    start=now();r.net.eval();net=r.net.get_base_model();tok=r.tok
    tok.padding_side='left'
    assert tok.eos_token_id==net.generation_config.eos_token_id
    rows=pack(items,tok,4096-limit)
    info=dict(n=0,input=0,output=0,uncut=0,exhausted=0,top_masked=0)
    with path.open('x')as f:
        for group in batches(rows,batch,budget,limit):
            width=len(group[-1][1]);n=len(group)
            x=np.full((n,width),tok.pad_token_id,np.int64);mask=np.zeros_like(x)
            for j,(u,p)in enumerate(group):x[j,-len(p):]=p;mask[j,-len(p):]=1
            uniforms=np.stack([stream(streams[u],limit)for u,p in group]) if streams else None
            matchers,executor=None,None
            if grammar:
                cache,executor=grammar
                matchers=[cache[dbs[u]].deep_copy()for u,_ in group]
            control=Processor(uniforms,tok.eos_token_id,matchers,executor,net.config.vocab_size)
            y=net.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),
                logits_processor=LogitsProcessorList([control]),do_sample=False,num_beams=1,use_cache=True,max_new_tokens=limit,
                pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,return_dict_in_generate=False)
            out=y[:,width:].tolist()
            flags=torch.cat(control.forced,1).tolist()if grammar else [None]*n
            for (u,p),z,forced in zip(group,out,flags):
                stop=tok.eos_token_id in z
                last=z.index(tok.eos_token_id)if stop else len(z)
                msg=tok.decode(z[:last],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                ids=z[:last+int(stop)]
                rejected=sum(forced[:len(ids)])if forced else 0
                if grammar:
                    m=cache[dbs[u]].deep_copy()
                    assert m.validate_tokens(ids)==len(ids),(u,ids,msg)
                info['input']+=len(p);info['output']+=len(ids)
                info['uncut']+=len(z)+width;info['exhausted']+=int(not stop);info['n']+=1
                info['top_masked']+=rejected
                print(json.dumps(dict(uid=u,inp=len(p),ids=ids,eos=stop,response=msg,top_masked=rejected),
                                  separators=(',',':')),file=f)
            f.flush()
    info.update(wall=now()-start)
    assert info['n']==len(items)
    return info
