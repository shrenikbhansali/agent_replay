"""Compute simulator potential outcomes. This stage reads only the questions and procedures."""
import argparse,json
from solver_data import path,ROOT,sha,read
from solver_tools import readout
from solver_prompts import ROLES,PROMPTS,prompt,message,encode
from solver_chat import encode_chat,readout2
from lmcore import make_run,meta,seed_all,now
import numpy as np,torch
from transformers import AutoModelForCausalLM,AutoTokenizer

def init(m):
    root=ROOT/'models'/m
    spec=read(ROOT/'env'/f'{m}.json')
    assert all((root/p).stat().st_size==q['bytes']for p,q in spec['files'].items())
    tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    lm=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,use_safetensors=True,attn_implementation='sdpa').to('cuda').eval()
    assert lm.config.max_position_embeddings>=4096
    assert tok.eos_token_id==lm.generation_config.eos_token_id
    return tok,lm,spec

def batches(rows,batch,size,limit):
    i=0
    while i<len(rows):
        j=i+1
        while j<len(rows)and j-i<batch and (len(rows[j][1])+limit)*(j-i+1)<=size:j+=1
        yield rows[i:j]
        i=j

@torch.inference_mode()
def decode(lm,tok,rows,limit=256,temp=0.):
    assert len(rows)>0
    n=len(rows);w=max(len(x)for _,x in rows)
    assert w+limit<=4096
    x=np.full((n,w),tok.pad_token_id,np.int64); m=np.zeros_like(x)
    for i,(k,p)in enumerate(rows):
        x[i,-len(p):]=p;m[i,-len(p):]=1
    settings=dict(do_sample=True,temperature=temp,top_p=.98)if temp>0 else dict(do_sample=False)
    y=lm.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(m,device='cuda'),
        **settings,num_beams=1,use_cache=True,max_new_tokens=limit,pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,return_dict_in_generate=False)
    out=y[:,w:].cpu().tolist()
    for (k,p),seq in zip(rows,out):
        stop=tok.eos_token_id in seq
        end=seq.index(tok.eos_token_id)if stop else len(seq)
        text=tok.decode(seq[:end],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        yield k,dict(inp=len(p),response=text,ids=seq[:end+int(stop)],eos=stop,padding=w+len(seq)-len(p)-end-int(stop))

def run(a):
    seed_all(a.seed)
    start=now()
    assert 0<=a.part<a.total and a.model in ('olmo1','olmo7','olmo13','smol17')
    f=path(a.split,'tasks')
    data=read(f)
    keys=list(data)[a.part::a.total]
    label=f'teach245_{a.split}_{a.model}_{a.version}_{a.part}of{a.total}'
    files=[__file__,*[ROOT/'src'/p for p in ('solver_data.py','solver_tools.py','solver_prompts.py')],
           ROOT/'env'/f'{a.model}.json',ROOT/'notes/245_solver_pre.md']
    if a.chat:files+=[ROOT/'src/solver_chat.py',ROOT/'notes/247_format_pre.md']
    if a.split=='learn' or a.model=='smol17':files+=[ROOT/'notes/255_stream_pre.md']
    dst=make_run(label,a,files)
    tok,lm,spec=init(a.model)
    print('start',a.model,a.split,torch.cuda.get_device_name(),len(keys),round(now()-start,2),flush=True)
    stats=dict(subjects=0,input=0,generated=0,uncut=0,wall=0,steps=0,exhausted=0,parseable=0)
    trace=dst/'solutions.jsonl'
    before=now()
    with trace.open('x')as fh:
        for role in a.roles:
            windows=encode_chat(tok,[data[k]for k in keys],role)if a.chat else encode(tok,[prompt(data[k],role)for k in keys])
            rows=sorted(zip(keys,windows),key=lambda x:len(x[1]))
            t=now()
            for batch in batches(rows,a.batch,a.toks,a.limit):
                for k,item in decode(lm,tok,batch,a.limit,a.temperature):
                    v=(readout2 if a.chat else readout)(item['response'],role)
                    stats['subjects']+=1
                    stats['input']+=item['inp']
                    stats['generated']+=len(item['ids'])
                    stats['uncut']+=item['inp']+len(item['ids'])+item['padding']
                    stats['exhausted']+=int(not item['eos'])
                    stats['parseable']+=int(v is not None)
                    print(json.dumps(dict(key=k,role=role,pred=v,**item),separators=(',',':')),file=fh)
                fh.flush()
                stats['steps']+=1
            print(role,stats['subjects'],stats['generated'],stats['exhausted'],stats['parseable'],round(now()-t,2),flush=True)
    assert stats['subjects']==len(keys)*len(a.roles)
    stats['wall']=now()-start
    meta(dst/'complete.json',dict(inputs=sha(f),records=sha(trace),version=torch.__version__,model=spec['revision'],
         gpu=torch.cuda.get_device_name(),vram=torch.cuda.max_memory_allocated()/2**20,**stats))
    print('done',stats,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7','olmo13','smol17'))
    p.add_argument('split')
    p.add_argument('version')
    p.add_argument('part',type=int)
    p.add_argument('total',type=int)
    p.add_argument('--roles',nargs='+',choices=list(PROMPTS),default=list(ROLES))
    p.add_argument('--chat',action='store_true')
    p.add_argument('--seed',type=int,default=245)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--toks',type=int,default=28672)
    p.add_argument('--limit',type=int,default=256)
    p.add_argument('--temperature',type=float,default=0.)
    run(p.parse_args())

