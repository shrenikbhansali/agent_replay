"""Shared causal LM operations for development fits. Decode and audit exact token IDs."""
import sqlite3
import os,sys,time,random,math,platform
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import cx937 as c
from cx937 import ROOT,ap,sha,read,put,hx

MODELS=("olmo7","olmo13","o37","o332","gr8","zd")
SYSTEM="Translate requests into structured calls. Follow the user's output format exactly. Do not perform the actions."
VIEWS="DFRL"
LR=1e-4

def messages(p):
    if isinstance(p,str):return [dict(role="system",content=SYSTEM),dict(role="user",content=p)]
    return p

def chat(tk,p):
    return tk.apply_chat_template(messages(p),tokenize=False,add_generation_prompt=True)

def inputs(tk,ps):
    return tk([chat(tk,p) for p in ps],add_special_tokens=False).input_ids

def stopped(tk,y):
    return bool(y and y[-1]==tk.eos_token_id)

def answer(tk,ids,cap=96,prefix=""):
    return c.unpack(tk,prefix,ids,cap=cap)

def tokenize(tk,steps):
    """Step = [(id, user prompt or messages, response string, mass), ...]."""
    specs={}
    for j,step in enumerate(steps):
        assert step and all(m>=0 for k,p,y,m in step)
        assert sum(v[3] for v in step)>0
        for k,p,y,m in step:
            if k in specs:assert specs[k]==(p,y),k
            specs[k]=(p,y)
    keys=list(specs)
    chats=[chat(tk,specs[k][0]) for k in keys]
    prompts=tk(chats,add_special_tokens=False).input_ids
    both=tk([s+specs[k][1] for k,s in zip(keys,chats)],add_special_tokens=False).input_ids
    enc={}
    for k,pi,bi in zip(keys,prompts,both,strict=True):
        assert pi and bi[:len(pi)]==pi,("boundary",k,pi[-5:],bi[len(pi)-5:len(pi)+2])
        yt=bi[len(pi):]
        assert yt and tk.eos_token_id not in yt and len(bi)+1<=4096
        assert c.decoded(tk,bi).endswith(specs[k][1]),("roundtrip",k)
        enc[k]=(pi,yt+[tk.eos_token_id])
    return [[(k,*enc[k],m) for k,p,y,m in step] for step in steps]

def summarize(rows):
    bills=dict(steps=len(rows),n=0,inp=0,out=0,mass=0.,nonzero=0)
    for step in rows:
        for k,p,y,w in step:
            bills["n"]+=1
            bills["inp"]+=len(p)
            bills["out"]+=len(y)
            bills["mass"]+=w
            bills["nonzero"]+=int(w>0)
    return bills

def init(m,seed,d,rank=8):
    import torch,peft,transformers
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig,get_peft_model,TaskType
    from lmcore import ADAPTERS
    assert m in MODELS
    ts=time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(int(seed)); random.seed(int(seed));np.random.seed(int(seed))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tk=c.get_tokenizer(m)
    meta=read(ROOT/"env"/(m+".json"))
    for fn,v in meta["files"].items():
        assert (ROOT/"models"/m/fn).stat().st_size==v["bytes"]
    base=AutoModelForCausalLM.from_pretrained(str(ROOT/"models"/m),local_files_only=True,
                trust_remote_code=False,dtype=torch.bfloat16,use_safetensors=True,
                attn_implementation="sdpa",device_map={"":0})
    base.config.use_cache=False
    cfg=LoraConfig(task_type=TaskType.CAUSAL_LM,r=rank,lora_alpha=rank*2,lora_dropout=0.,
                   target_modules=ADAPTERS["full"],bias="none")
    net=get_peft_model(base,cfg);net.eval()
    params=[v for k,v in net.named_parameters() if v.requires_grad]
    assert params and all(p.is_cuda and p.dtype==torch.float32 for p in params)
    scale=float(getattr(base.config,"logits_scaling",1.0))
    r=SimpleNamespace(tok=tk,decoder=base.model,net=net,params=params,name=m,scale=scale,
                     opt=None, budget=2048 if m=="o332" else (4096 if m=="olmo13" else 5120))
    # Check the exact logits including model-specific scaling on several assistant tokens.
    prompt="Test. Write one function call."
    z=tokenize(tk,[[("probe",prompt,'average {"numbers":[1,2]}',1.)]])[0][0]
    ids=torch.tensor([z[1]+z[2][:-1]],device="cuda")
    with torch.no_grad():
        ref=net(input_ids=ids,use_cache=False).logits[0,-6:]
        chk=readout(r,r.decoder(input_ids=ids,use_cache=False).last_hidden_state[0,-6:])
        err=float((ref.float()-chk.float()).abs().max())
        assert err<.25 and torch.isfinite(chk).all(),err
    setup=dict(model=m,base=meta,device=torch.cuda.get_device_name(),torch=torch.__version__,
               transformers=transformers.__version__,peft=peft.__version__,python=platform.python_version(),
               seed=int(seed),rank=rank,scale=scale,trainable=sum(z.numel() for z in params),
               max_logit_diff=err,load_s=time.monotonic()-ts,stop=tk.eos_token_id,template=chat(tk,prompt))
    put(d/"environment.json",setup,True)
    print("loaded",m,setup["device"],"logits",err,"scale",scale,"seconds",round(setup["load_s"],1),flush=True)
    return r

def readout(r,h):
    return r.net.get_base_model().lm_head(h)/r.scale

def train(r,rows,lr=LR,token_weight=None):
    """Normalize response loss per example, then weight inside the optimizer step.

    Row indices, not dataset IDs, address weights so repeated presentations can
    receive independent masses, including explicit zero-credit control forwards.
    """
    import torch
    core=ap.core
    r.opt=None
    opt=torch.optim.AdamW(r.params,lr=lr,weight_decay=.01,fused=True)
    r.net.train()
    bill=summarize(rows)
    bill.update(padded=0,loss=[],grad=[],lr=lr)
    for j,step in enumerate(rows):
        batch=[(i,p,a) for i,(k,p,a,w) in enumerate(step)]
        mass=sum(w for _,_,_,w in step)
        assert mass>0
        for g in opt.param_groups:g["lr"]=core.adjust(j,len(rows),lr)
        opt.zero_grad(set_to_none=True)
        loss_total=torch.zeros((),device="cuda")
        for micro in core.stepsizes(sorted(batch,key=lambda x:len(x[1])+len(x[2])),tokens=r.budget):
            ids,target,owner,pos=core.pack(r.tok,micro)
            bill["padded"]+=int(ids.numel())
            hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=readout(r,hidden[owner,pos])
            losses=torch.nn.functional.cross_entropy(logits.float(),target,reduction="none")
            if token_weight is None:
                weights=torch.tensor([step[i][3]/len(a) for i,p,a in micro],device="cuda",dtype=torch.float32)[owner]
            else:
                weights=torch.tensor([w for i,p,a in micro for w in token_weight(step[i])],device="cuda",dtype=torch.float32)
            loss=(losses*weights).sum()/mass
            loss.backward();loss_total+=loss.detach()
            del ids,hidden,logits,losses,loss,weights
        norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
        opt.step()
        bill["loss"].append(round(float(loss_total),8))
        bill["grad"].append(round(float(norm),7))
    opt.zero_grad(set_to_none=True)
    r.net.eval()
    return bill

def generate(r,seqs,cap=96):
    large=r.name=="o332"
    return c.greedy(r,seqs,bs=32 if large else 64,cap=cap,budget=18000 if large else 32768)

def prompt(x,v,b,st=3):
    return ap.render_prompt(x["q"],st,v,b,exclude_key=x["key"])

def panel(items,b):
    return [prompt(x,v,b) for x in items for v in VIEWS]

def requests(b):
    return {k:b[k] for k in ("wave1","dev_eval")}

def grade(tk,gens,items,views=VIEWS,cap=96):
    assert len(gens)==len(views)*len(items)
    fields=("strict","joint","method","valid","keyset","bag","stopped")
    grades=[]
    for i,y in enumerate(gens):
        x=items[i//len(views)]
        z=c.assessed(answer(tk,y,cap),x)[0]
        grades.append([z[k] for k in fields])
    mat=np.array(grades,dtype=int).reshape(len(items),len(views),len(fields))
    return {k:mat[:,:,i] for i,k in enumerate(fields)}

def report(g,items,views=VIEWS):
    masks={"all":np.ones(len(items),bool)}
    if "novel_strict" in items[0]:masks["novel"]=np.array([bool(x["novel_strict"]) for x in items])
    return {sub:{k:{v:round(100*float(r),4) for v,r in zip(views,a[mask].mean(0))}
                   for k,a in g.items()} for sub,mask in masks.items()}

def checkbill(bill,rows):
    assert all(bill[k]==v for k,v in summarize(rows).items())
    assert 0<bill["lr"]<.01 and bill["padded"]>=bill["inp"]+bill["out"]-bill["n"]
    for k in ("loss","grad"):
        z=np.array(bill[k]);assert np.isfinite(z).all() and (z>=0).all() and len(z)==len(rows)

