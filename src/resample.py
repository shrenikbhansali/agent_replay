"""380. Same-three-call alternative using two further samples at a fixed temperature."""
from rep373 import ROOT,OUT,SEEDS,read,sha,write,tasks,TASKS,args as older,name as prevname,files as prevfiles,NS
from schoollm import loadweights
import os,sys,json,numpy as np
SEED=3731
HERE=OUT/'sample380'
EXTRAS={'A':('D',380100),'B':('D',380200),'C':('M',380300),'E':('M',380400)}
def files(s):return prevfiles(s)+[ROOT/'src'/'resample.py',ROOT/'notes'/'380_sampling_pre.md']
def name(s,v):return f'sample380_{s}_{v}'
def args(s,v):
    assert s in ('1','7')and v in ('D','M')
    return NS(size=s,variant=v,seed=SEED,limit=160,temperature=.7,top_p=1.,top_k=0)
def prior(s,v):
    [p]=(ROOT/'runs').glob(prevname(s,v,SEED)+'_*/complete.json')
    d=p.parent;r=read(p)
    assert read(d/'args.json')==vars(older(s,v,SEED))and d.name.endswith('_'+r['job'])
    h=read(d/'hashes.json')
    assert h=={q.name:sha(q)for q in prevfiles(s)}and all(sha(d/'code'/f)==t for f,t in h.items())
    assert r['adapter']==sha(d/'adapter.safetensors')and r['requests']==sha(TASKS)
    assert not r['cudnn']
    return d,r
def decode(r,text,path,seed,batch=64,toks=32768,limit=160):
    import torch
    from sql_write import pack as prompts_to_ids,batches as chunks
    from lmcore import now
    t=now();r.net.eval()
    net=r.net.get_base_model();tok=r.tok
    tok.padding_side='left'
    assert tok.eos_token_id==net.generation_config.eos_token_id
    rows=prompts_to_ids(text,tok,4096-limit)
    info=dict(input=0,output=0,uncut=0,exhausted=0,n=0)
    with torch.inference_mode(),path.open('x')as f:
        for k,z in enumerate(chunks(rows,batch,toks,limit)):
            width=len(z[-1][1]);n=len(z)
            x=np.full((n,width),tok.pad_token_id,np.int64)
            mask=np.zeros_like(x)
            for j,(u,p)in enumerate(z):x[j,-len(p):]=p;mask[j,-len(p):]=1
            assert k<100
            torch.manual_seed(seed+k)
            out=net.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),
                do_sample=True,temperature=0.7,top_k=0,top_p=1.,num_beams=1,use_cache=True,max_new_tokens=limit,pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,return_dict_in_generate=False)
            result=out[:,width:].cpu().tolist()
            for (u,p),y in zip(z,result):
                stop=tok.eos_token_id in y
                last=y.index(tok.eos_token_id)if stop else len(y)
                msg=tok.decode(y[:last],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                info['input']+=len(p);info['output']+=last+int(stop)
                info['uncut']+=len(y)+width;info['exhausted']+=int(not stop);info['n']+=1
                print(json.dumps(dict(uid=u,inp=len(p),ids=y[:last+int(stop)],eos=stop,response=msg),separators=(',',':')),file=f)
            f.flush()
            if k%6==0:print('decode',info['n'],info['exhausted'],round(now()-t,1),flush=True)
    info['wall']=now()-t
    assert info['n']==len(text)
    return info
def run(s,v):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(3);t0=now()
    a=args(s,v);p,z=prior(s,v)
    d=make_run(name(s,v),a,files(s))
    r=get_reader('olmo'+s,a.seed,d,lr=1.e-4)
    r.reset();loadweights(r,p/'adapter.safetensors')
    out=dict(cudnn=torch.backends.cuda.cudnn_sdp_enabled(),requests=sha(TASKS),model=sha(p/'complete.json'),
        adapter=z['adapter'],job=os.environ['SLURM_JOB_ID'],routes={})
    for g,(b,seed)in EXTRAS.items():
        f=d/(g+'.jsonl')
        cost=decode(r,tasks(b),f,seed,limit=a.limit)
        out['routes'][g]=dict(cost=cost,output=sha(f),seed=seed,base=b)
        print('sampled',s,v,g,cost,flush=True)
    out.update(elapsed=now()-t0,memory=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',out)
    print('complete',s,v,round(out['elapsed'],1),out['memory'])
if __name__=='__main__':run(*sys.argv[1:])
