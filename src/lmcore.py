"""Shared local LoRA engine with fixed, single-token outputs and independent resets."""
from __future__ import annotations

from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import peft
import torch
from torch.nn import functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model

ROOT=Path(__file__).resolve().parents[1]
ADAPTERS={
    'qk':['q_proj','k_proj'],
    'vo':['v_proj','o_proj'],
    'all':['q_proj','k_proj','v_proj','o_proj'],
    'mlp':['gate_proj','up_proj','down_proj'],
    'full':['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
}


def meta(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_run(label, args, files):
    job=os.environ.get('SLURM_JOB_ID',str(time.time_ns()))
    out=ROOT/'runs'/f'{label}_{job}'
    out.mkdir(exist_ok=False,parents=True)
    code=out/'code'
    code.mkdir()
    hashes={}
    for p in [Path(__file__),*map(Path,files)]:
        (code/p.name).write_bytes(p.read_bytes())
        hashes[p.name]=sha(p)
    meta(out/'args.json',vars(args))
    meta(out/'hashes.json',hashes)
    return out


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def now():
    if torch.cuda.is_available():torch.cuda.synchronize()
    return time.monotonic()


class Reader:
    def __init__(self,name,seed,out,labels=(' N',' Y'),target='all',rank=8,lr=1e-4):
        before=time.monotonic()
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        seed_all(seed)
        self.name=name
        self.seed=seed
        self.output=out
        self.lr=lr
        self.path=ROOT/'models'/name
        modelmeta=json.loads((ROOT/'env'/f'{name}.json').read_text())
        for file,v in modelmeta['files'].items():
            assert (self.path/file).stat().st_size==v['bytes']
        self.tok=AutoTokenizer.from_pretrained(str(self.path),local_files_only=True,trust_remote_code=False)
        self.tok.padding_side='right'
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        self.labels=labels
        ids=[self.tok.encode(w,add_special_tokens=False) for w in labels]
        if not all(len(x)==1 for x in ids) or len({x[0] for x in ids})!=len(labels):
            raise ValueError(f'Not distinct one-token labels: {labels} -> {ids}')
        self.ids=[x[0] for x in ids]
        base=AutoModelForCausalLM.from_pretrained(str(self.path),local_files_only=True,trust_remote_code=False,
                                                  dtype=torch.bfloat16,use_safetensors=True,attn_implementation='sdpa')
        base.config.use_cache=False
        opts=LoraConfig(task_type=TaskType.CAUSAL_LM,r=rank,lora_alpha=rank*2,lora_dropout=0.,
                        target_modules=ADAPTERS[target],bias='none')
        self.net=get_peft_model(base,opts).to('cuda')
        self.params=[p for p in self.net.parameters() if p.requires_grad]
        assert self.params and all(p.dtype==torch.float32 for p in self.params)
        self.initial=[p.detach().clone() for p in self.params]
        self.decoder=base.model
        self.weights=base.lm_head.weight[self.ids].detach().contiguous().float()
        assert base.lm_head.bias is None
        self.training=True
        self.counts={}
        self.device=torch.cuda.get_device_name()
        self.setup=now()-before
        env=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
                 peft=peft.__version__,numpy=np.__version__,cuda=torch.version.cuda,gpu=self.device,
                 model=modelmeta,tunable=sum(p.numel() for p in self.params),target=target,rank=rank,
                 seed=seed,choices=labels,ids=self.ids,setup_s=self.setup,adapter='float32',base='bfloat16',
                 readout='frozen output rows in float32 at final non-padding token')
        meta(out/'environment.json',env)
        print('Reader',name,self.device,'initialized',round(self.setup,2),'s',env['tunable'],'trainable')
        self.opt=None

    @torch.no_grad()
    def reset(self):
        self.opt=None
        gc.collect()
        seed_all(self.seed)
        for p,v in zip(self.params,self.initial):
            p.copy_(v)
            p.grad=None
        self.opt=torch.optim.AdamW(self.params,lr=self.lr,weight_decay=.01,fused=True)
        self.counts={k:0 for k in ['train','eval','train_padded','eval_padded','steps']}
        torch.cuda.reset_peak_memory_stats()

    def encode(self, texts):
        """Right padding is causal. No later pad can affect a scored state."""
        enc=self.tok(texts,return_tensors='pt',add_special_tokens=False,padding=True,pad_to_multiple_of=8)
        index=enc.attention_mask.sum(1)-1
        if index.min()<0 or index.max()>=self.net.config.max_position_embeddings:
            raise ValueError('empty or oversize prompt')
        return enc.input_ids.cuda(),index.cuda(),int(index.sum())+len(texts)

    def check_suffix(self,texts):
        for t in texts:
            x=self.tok.encode(t,add_special_tokens=False)
            for idx,suffix in zip(self.ids,self.labels):
                assert self.tok.encode(t+suffix,add_special_tokens=False)==x+[idx],(idx,suffix,t[-60:])

    def hidden(self, batch, part='eval'):
        ids,index,real=batch
        self.counts[part]+=real
        self.counts[part+'_padded']+=ids.numel()
        z=self.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
        return z[torch.arange(len(index),device=z.device),index].float()

    def logits(self, batch, part='eval'):
        return F.linear(self.hidden(batch,part),self.weights)

    @torch.no_grad()
    def verify(self, batch):
        ids,index,_=batch
        self.net.eval()
        z=self.net(input_ids=ids,use_cache=False).logits
        official=z[torch.arange(len(index),device=ids.device),index][:,self.ids].float()
        fast=self.logits(batch)
        gap=(official-fast).abs().max().item()
        print('logit max error vs BF16 output',gap)
        # Float32 readout avoids rounding back to BF16. 0.2 is above one rounding unit at logits < 32.
        assert gap<0.2 and torch.isfinite(fast).all()
        return gap

    def step(self,batch,ys,extra=None):
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        z=self.logits(batch,'train')
        loss=F.cross_entropy(z,ys) if extra is None else extra(z,ys)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        self.opt.step()
        self.counts['steps']+=1
        return torch.stack((loss.detach(),norm.detach()))

    @torch.inference_mode()
    def predict(self,batches):
        self.net.eval()
        return torch.cat([self.logits(b) for b in batches],dim=0).softmax(-1).cpu().numpy()

    def save(self, dest):
        self.net.save_pretrained(str(dest),safe_serialization=True)
        return sum(p.stat().st_size for p in dest.rglob('*') if p.is_file())
