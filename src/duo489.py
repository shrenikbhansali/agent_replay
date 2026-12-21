"""Finite local user + tool-policy interactions. Never read the reward action program."""
from surface489 import ROOT,OUT,DOC,READY,STOP,checked,CAP,HORIZON,CUSTOMER,read,write,sha,digest,token,user,agent,menu,clean,parse,request,Path,os,sys
from catalog488 import PRIVATE,roster
from retail488 import reset,state,invoke,END
from collections import Counter
from types import SimpleNamespace as NS
import json,math
def params(model):
    assert model in ('zd','olmo13')
    return NS(model=model,customer=CUSTOMER,seed=4891,limit=HORIZON,group=12,tokens=23552,split='pilot')
def files():
    return [Path(__file__),DOC,READY,ROOT/'notes/489_pre.md',ROOT/'src/lmcore.py']+[ROOT/'src'/(f+'.py')for f in
            ('retail488','catalog488','surface489')]+[ROOT/'env'/(m+'.json')for m in ('zd','olmo7','olmo13')]
def name(a):return 'store489_'+a.model
def participants():
    s=roster();assert s['simulator']==sha(PRIVATE)
    return {k:v for k,v in read(PRIVATE).items()if k in s['split']['pilot']}
def chunks(inputs,budget,group):
    order=sorted(inputs,key=lambda k:len(inputs[k][0]))
    rows=[]
    for k in order:
        if rows and ((len(rows)+1)*len(inputs[k][0])>budget or len(rows)>=group):
            yield rows;rows=[]
        rows.append(k)
    if rows:yield rows
def load_model(model):
    import torch
    from transformers import AutoModelForCausalLM
    files0=read(ROOT/'env'/(model+'.json'))
    for k,z in files0['files'].items():assert (ROOT/'models'/model/k).stat().st_size==z['bytes']
    t=token(model)
    net=AutoModelForCausalLM.from_pretrained(str(ROOT/'models'/model),local_files_only=True,trust_remote_code=False,
         dtype=torch.bfloat16,use_safetensors=True,attn_implementation='sdpa').eval().to('cuda')
    assert t.eos_token_id==net.generation_config.eos_token_id
    return t,net
def generate(r,role,inputs,budget,group):
    import torch
    t,net=r;out={}
    with torch.inference_mode():
        for ids0 in chunks(inputs,budget,group):
            width=max(len(inputs[k][0])for k in ids0)
            pad=t.pad_token_id
            x=torch.full((len(ids0),width),pad,device='cuda',dtype=torch.long)
            m=torch.zeros_like(x)
            for i,k in enumerate(ids0):
                y=inputs[k][0]
                x[i,-len(y):]=torch.tensor(y,dtype=torch.long,device='cuda');m[i,-len(y):]=1
            a=net.generate(input_ids=x,attention_mask=m,do_sample=False,use_cache=True,num_beams=1,
                max_new_tokens=CAP[role],eos_token_id=t.eos_token_id,pad_token_id=pad,return_dict_in_generate=False)
            rows=a[:,width:].cpu().tolist()
            for k,raw in zip(ids0,rows):
                stop=t.eos_token_id in raw
                ids=raw[:raw.index(t.eos_token_id)+1]if stop else raw
                text=t.decode(ids[:-1]if stop else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                out[k]=dict(role=role,inp=len(inputs[k][0]),ids=ids,eos=stop,text=text,context=inputs[k][1],
                            batch_input=width,batch_output=len(raw))
    return out
def render(role,t,h,private=None):
    if role=='agent':
        assert private is None
        return request(t,role,agent(),h)
    assert role=='user'and private is not None
    return request(t,role,user(private),[a for a in h if a[0]!='tool'])
def run(*argv):
    import torch
    from lmcore import seed_all,make_run,now
    os.umask(0o077)
    a=params(*argv);seed_all(a.seed);torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    start=now();checked()
    missions=participants();keys=list(missions)
    dst=make_run(name(a),a,files())
    models={'user':load_model(a.customer),'agent':load_model(a.model)}
    traces={k:[]for k in keys};seen={k:[]for k in keys};db={k:reset()for k in keys}
    active=dict.fromkeys(keys,'user')
    ends={};used=Counter();setup=now()-start
    print('ready',a.model,len(keys),round(setup,1),flush=True)
    for step in range(a.limit):
        for role in ('user','agent'):
            jobs=[k for k in keys if active.get(k)==role]
            if not jobs:continue
            t=models[role][0]
            inputs={k:render(role,t,seen[k],missions[k]if role=='user'else None)for k in jobs}
            turn=generate(models[role],role,inputs,a.tokens,a.group)
            for k in jobs:
                e=turn[k];msg=clean(e['text'],role)
                used[role+'_actions']+=1;used[role+'_input']+=e['inp'];used[role+'_output']+=len(e['ids'])
                if role=='user':
                    if STOP in msg:ends[k]='customer_stop'
                    else:seen[k].append(['customer',msg]);active[k]='agent'
                else:
                    call,mode=parse(msg);e.update(call=call,format=mode)
                    act=call['name'];kw=call['arguments']
                    if act=='respond':
                        seen[k].append(['agent',kw['content']]);active[k]='user'
                    else:
                        output=invoke(db[k],act,kw)
                        e['result']=output;seen[k].append(['tool',call,output])
                        if act==END:ends[k]='transfer'
                        else:active[k]='agent'
                    if k not in ends and step+1==a.limit:ends[k]='limit'
                traces[k].append(e)
                if k in ends:del active[k]
        print('round',step+1,'active',len(active),'elapsed',round(now()-start,1),flush=True)
        if not active:break
    assert not active and set(ends)==set(keys)
    actions={k:dict(turns=traces[k],exit=ends[k],final=state(db[k]))for k in keys}
    receipt=dict(inputs=sha(DOC),sim=sha(READY),job=os.environ['SLURM_JOB_ID'],roster=digest(keys),used=dict(used),
         output=write(dst/'turns.json',actions),setup=setup,elapsed=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    print('locked',write(dst/'complete.json',receipt),receipt['used'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
