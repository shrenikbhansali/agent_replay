"""Generate SQL from the exposed tool memory only, with no access to gold queries or databases."""
import argparse,json
import torch,numpy as np
from transformers import AutoModelForCausalLM,AutoTokenizer
from lmcore import ROOT,make_run,now,sha,meta
import hashlib
def prep(m,study=242):
    name={242:'sql242',260:'bundles260',264:'follow264'}[study]
    return ROOT/'results'/'skills'/'spider'/f'{name}_{m}'
def htxt(t):return hashlib.sha256(t.encode()).hexdigest()

def requests(a):
    f=prep(a.guide,a.study)/'prompts.json'
    data=json.loads(f.read_text())
    keys=sorted(data)[a.part::a.total]
    assert len(keys)>0 and all(htxt(data[k])==k for k in keys)
    return f,[(k,data[k])for k in keys]

def show(t,text):
    return t.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True)
def pack(items,tok,cap):
    raw=[show(tok,text)for k,text in items]
    prompts=tok(raw,add_special_tokens=False).input_ids
    assert max(map(len,prompts))<=cap,max(map(len,prompts))
    return sorted(zip([k for k,x in items],prompts),key=lambda x:len(x[1]))
def batches(rows,batch,size,limit):
    i=0
    while i<len(rows):
        j=i+1
        while j<len(rows)and j-i<batch and (len(rows[j][1])+limit)*(j-i+1)<=size:j+=1
        yield rows[i:j]
        i=j

@torch.inference_mode()
def run(a):
    start=now()
    assert 0<=a.part<a.total
    source,items=requests(a)
    extra=[] if a.study==242 else [ROOT/'src/bundle_plan.py',ROOT/'notes/260_bundles_pre.md']
    if a.study==264:extra+=[ROOT/'src/follow_plan.py',ROOT/'notes/264_flip_pre.md']
    dst=make_run(f'write{a.study}_{a.guide}_{a.model}_{a.part}of{a.total}',a,
        [__file__,ROOT/'src/sql_plan.py',ROOT/'notes/242_sql_pre.md',ROOT/'env'/f'{a.model}.json']+extra)
    root=ROOT/'models'/a.model
    spec=json.loads((ROOT/'env'/f'{a.model}.json').read_text())
    assert all((root/p).stat().st_size==q['bytes']for p,q in spec['files'].items())
    torch.manual_seed(242)
    t=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
    t.padding_side='left'
    if t.pad_token_id is None:t.pad_token=t.eos_token
    rows=pack(items,t,4096-a.limit)
    print('workload',len(rows),len(rows[-1][1]),now()-start,flush=True)
    lm=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,use_safetensors=True,attn_implementation='sdpa').to('cuda').eval()
    assert lm.config.max_position_embeddings>=4096
    assert t.eos_token_id==lm.generation_config.eos_token_id
    print('ready',a.model,torch.cuda.get_device_name(),round(now()-start,2),flush=True)
    stats=dict(subjects=0,input=0,generated=0,uncut=0,wall=0,steps=0,exhausted=0)
    trace=dst/'generations.jsonl'
    before=now()
    with trace.open('x')as f:
        for j,b in enumerate(batches(rows,a.batch,a.toks,a.limit)):
            n=len(b)
            w=len(b[-1][1])
            x=np.full((n,w),t.pad_token_id,np.int64)
            m=np.zeros_like(x)
            for i,(k,p)in enumerate(b):
                x[i,-len(p):]=p;m[i,-len(p):]=1
            y=lm.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(m,device='cuda'),
                   do_sample=False,num_beams=1,use_cache=True,max_new_tokens=a.limit,
                   pad_token_id=t.pad_token_id,eos_token_id=t.eos_token_id,return_dict_in_generate=False)
            out=y[:,w:].cpu().tolist()
            for (k,p),seq in zip(b,out):
                stop=t.eos_token_id in seq
                end=seq.index(t.eos_token_id)if stop else len(seq)
                stats['input']+=len(p)
                stats['generated']+=end+int(stop)
                stats['uncut']+=w+len(seq)
                stats['exhausted']+=int(not stop)
                stats['subjects']+=1
                text=t.decode(seq[:end],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                line=dict(key=k,inp=len(p),response=text,ids=seq[:end+int(stop)],eos=stop)
                print(json.dumps(line,separators=(',',':')),file=f)
            f.flush()
            stats['steps']=j+1
            if j%5==0:print('batch',j+1,stats['subjects'],stats['exhausted'],round(now()-before,2),flush=True)
    assert stats['subjects']==len(items)
    stats['wall']=now()-start
    meta(dst/'complete.json',dict(inputs=sha(source),records=sha(trace),version=torch.__version__,model=spec['revision'],
         gpu=torch.cuda.get_device_name(),vram=torch.cuda.max_memory_allocated()/2**20,**stats))
    print('done',stats,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('guide')
    p.add_argument('model')
    p.add_argument('part',type=int)
    p.add_argument('total',type=int)
    p.add_argument('--batch',type=int,default=56)
    p.add_argument('--toks',type=int,default=24576)
    p.add_argument('--study',type=int,choices=[242,260,264],default=242)
    p.add_argument('--limit',type=int,default=128)
    run(p.parse_args())
