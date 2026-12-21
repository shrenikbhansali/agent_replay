"""354. Train a generative successor only from approved text. Do not load any outcome data."""
from school import ROOT,HOME,DEST,loc,stem,corpus,prompts,sources,batches,sha,read,write
from types import SimpleNamespace as NS
import sys,time,math,hashlib,json,numpy as np,os
def scripts(size):
    return sources()+[ROOT/'src'/p for p in ('drafts.py','schema_load.py','shop_world.py','skill_prior.py','lmcore.py',
             'sql_write.py','schoollm.py')]+[ROOT/'env'/f'olmo{size}.json']
def tag(m,width,collection,size,seed):return f'query354_{stem(m,width,collection)}_{size}_{seed}'
def encode(tok,text):
    raw=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True)
    return tok.encode(raw,add_special_tokens=False)
def tokenize(tok,data):
    q=[tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,add_generation_prompt=True)for u,t,a in data]
    x=tok(q,add_special_tokens=False).input_ids
    y=tok([v for u,t,v in data],add_special_tokens=False).input_ids
    out=[]
    for (u,t,s),p,r in zip(data,x,y):
        assert tok.decode(r,skip_special_tokens=False,clean_up_tokenization_spaces=False)==s
        assert tok.eos_token_id not in r and p and r
        assert len(p)+len(r)+1<=4096
        out.append((u,p,r+[tok.eos_token_id]))
    return out
def stepsizes(rows,tokens=7168):
    group=[];w=0
    for a in rows:
        n=len(a[1])+len(a[2])
        if group and max(n,w)*(1+len(group))>tokens:
            yield group;group=[];w=0
        group.append(a);w=max(w,n)
    if group:yield group
def pack(tok,rows):
    import torch
    n=len(rows);width=max(len(p)+len(r)for u,p,r in rows)
    x=np.full((n,width),tok.pad_token_id,np.int64)
    y=np.full((n,width),-100,np.int64)
    for i,(u,p,r)in enumerate(rows):
        x[i,:len(p)]=p;x[i,len(p):len(p)+len(r)]=r
        y[i,len(p):len(p)+len(r)]=r
    w=y[:,1:]
    idx=np.nonzero(w!=-100)
    return [torch.as_tensor(z,device='cuda')for z in (x[:,:-1].copy(),w[idx],*idx)]
def supervise(r,rows):
    import torch
    ids,target,i,j=pack(r.tok,rows)
    y=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
    z=r.net.get_base_model().lm_head(y[i,j])
    return torch.nn.functional.cross_entropy(z.float(),target,reduction='sum'),ids.numel()
def verify(r,rows):
    import torch
    sample=sorted(rows,key=lambda u:len(u[1])+len(u[2]))[:3]
    with torch.no_grad():
        a,_=supervise(r,sample)
        ids,target,i,j=pack(r.tok,sample)
        full=r.net(input_ids=ids,use_cache=False).logits
        b=torch.nn.functional.cross_entropy(full[i,j].float(),target,reduction='sum')
        error=float((b-a).abs()/target.numel())
        assert error<.025,(float(a),float(b),error)
    return error
def adjust(j,total,peak):
    warm=max(1,round(.03*total))
    if j<warm:return peak*(j+1)/warm
    return peak*(.1+.45*(1+math.cos(math.pi*(j+1-warm)/(total-warm))))
def teach(r,data,order,peak):
    import torch
    from lmcore import now
    r.reset();r.net.train()
    t=now();log=[]
    for j,batch in enumerate(order):
        rows=[data[i]for i in batch]
        l=adjust(j,len(order),peak)
        for group in r.opt.param_groups:group['lr']=l
        r.opt.zero_grad(set_to_none=True)
        n=sum(len(row[2])for row in rows);real=sum(len(row[1])for row in rows)
        avg=0;used=0
        for z in stepsizes(rows):
            loss,k=supervise(r,z);used+=k
            (loss/n).backward()
            avg+=loss.detach()
        grad=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        r.opt.step()
        log.append(dict(loss=float(avg/n),input=real,output=n,padded=used,grad=grad,lr=l))
        if j%24==0 or j==len(order)-1:print('train',j+1,round(log[-1]['loss'],4),round(grad,3),round(l,8),round(now()-t,1),flush=True)
    r.opt.zero_grad(set_to_none=True)
    return log
def decode(r,text,path,batch=64,toks=32768,limit=160):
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
            out=net.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),
                do_sample=False,num_beams=1,use_cache=True,max_new_tokens=limit,pad_token_id=tok.pad_token_id,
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
def save(r,path):
    from safetensors.torch import save_file
    import torch
    state={k:v.detach().contiguous().cpu()for k,v in r.net.named_parameters()if v.requires_grad}
    assert len(state)==len(r.params)and all('lora_'in k and torch.isfinite(v).all() for k,v in state.items())
    save_file(state,str(path))
    return sha(path)
def loadweights(r,path):
    from safetensors.torch import load_file
    import torch
    a=load_file(str(path),device='cpu')
    with torch.no_grad():
        for k,v in r.net.named_parameters():
            if not v.requires_grad:continue
            z=a.pop(k)
            assert z.shape==v.shape and z.dtype==v.dtype
            v.copy_(z)
    assert not a
def run(m,width,collection,size,seed):
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    width=int(width);seed=int(seed)
    torch.set_num_threads(3);start=now()
    a=NS(m=m,width=width,collection=collection,size=size,seed=seed,rank=8,steps=0 if collection=='base'else 192,
        batch=16,peak=1.e-4,limit=160)
    d=make_run(tag(m,width,collection,size,seed),a,scripts(size))
    r=get_reader('olmo'+size,seed,d,lr=a.peak)
    assert r.net.get_base_model().model is r.decoder
    r.reset()
    out={}
    if a.steps:
        data=tokenize(r.tok,corpus(m,width,collection))
        order=batches(seed,len(data),steps=a.steps,batch=a.batch)
        print('corpus',len(data),max(len(q)+len(y)for u,q,y in data),round(now()-start,2),flush=True)
        out['begin']=verify(r,data)
        out['corpus']=sha(loc(m,width,collection))
        hist=teach(r,data,order,a.peak)
        out['end']=verify(r,data)
        out['adapter']=save(r,d/'adapter.safetensors')
        out['trace']=write(d/'train.json',dict(steps=order,stats=hist))
    out['trained']=now()-start
    path=d/'outputs.jsonl'
    out['requests']=sha(DEST/'requests.json')
    out['cost']=decode(r,prompts(),path)
    out['output']=sha(path)
    out['job']=os.environ['SLURM_JOB_ID']
    out['elapsed']=now()-start;out['memory']=torch.cuda.max_memory_allocated()/2**20
    meta(d/'complete.json',out)
    print('complete',collection,size,out['cost'],round(out['elapsed'],1),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
