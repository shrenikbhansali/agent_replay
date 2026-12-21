"""Completion-normalized LoRA and greedy evaluations using only the approved bank."""
import argparse,json,hashlib
import numpy as np,torch
from torch.nn.functional import cross_entropy
from peft import LoraConfig,TaskType,get_peft_model
from lmcore import ROOT,make_run,now,seed_all,ADAPTERS,meta
from solver_collect import init,decode,batches
from solver_data import read,path,sha,hashid
from solver_chat import encode_chat,readout2
from solver_bank import program_path,Index

def trainable(base,r=8):
    base.config.use_cache=False
    cfg=LoraConfig(task_type=TaskType.CAUSAL_LM,r=r,lora_alpha=2*r,lora_dropout=0.,
                target_modules=ADAPTERS['full'],bias='none')
    net=get_peft_model(base,cfg).to('cuda')
    params=[p for p in net.parameters()if p.requires_grad]
    assert params and all(p.dtype==torch.float32 for p in params)
    return net,params

def lessons(tok,bank):
    qs=[r['q']for r in bank]
    inputs=encode_chat(tok,qs,'free',[[] for _ in qs])
    answers=tok([r['text']for r in bank],add_special_tokens=False).input_ids
    records=[]
    for item,src,tgt in zip(bank,inputs,answers):
        assert readout2(item['text'],'free')==item['pred'] and item['pred'] is not None
        assert len(tgt)>0 and sum(map(len,(src,tgt)))<1024
        assert tok.eos_token_id not in tgt and tok.bos_token_id not in tgt
        records.append((item['uid'],src,tgt+[tok.eos_token_id]))
    return records

def pack(tok,rows):
    n=len(rows)
    width=max(len(x)+len(y)-1 for _,x,y in rows)
    a=np.full((n,width),tok.pad_token_id,np.int64)
    mask=np.zeros_like(a)
    labels=[];row=[];col=[];w=[]
    for i,(_,x,y)in enumerate(rows):
        t=len(x)+len(y)-1
        a[i,:t]=x+y[:-1]
        mask[i,:t]=1
        row.extend([i]*len(y))
        col.extend(range(len(x)-1,t))
        labels.extend(y)
        w.extend([1./(len(y)*n)]*len(y))
    assert abs(sum(w)-1)<1e-8
    return tuple(torch.as_tensor(x,device='cuda')for x in (a,mask,row,col,labels,w))

def step(base,params,opt,tensors):
    ids,mask,row,col,labels,w=tensors
    opt.zero_grad(set_to_none=True)
    hidden=base.model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
    logits=base.lm_head(hidden[row,col])
    lossvec=cross_entropy(logits.float(),labels,reduction='none')
    loss=lossvec@w
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack((loss.detach(),norm.detach()))

def fit(a,tok,base,net,params,examples,dst):
    start=now()
    records=lessons(tok,examples)
    rng=np.random.default_rng(a.seed)
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.01,fused=True)
    net.train()
    log=[];order=[];stats=dict(rows=0,targets=0,tokens=0,padded=0,steps=0)
    for i in range(a.epochs):
        ids=rng.permutation(len(records))
        tracks=[]
        for start_id in range(0,len(records),a.bs):
            r=[records[j]for j in ids[start_id:start_id+a.bs]]
            order.extend([u for u,_,_ in r])
            t=pack(tok,r)
            stats['rows']+=len(r)
            stats['targets']+=t[4].numel()
            stats['tokens']+=sum(len(x)+len(y)for uid,x,y in r)
            stats['padded']+=t[0].numel()+len(r)
            stats['steps']+=1
            tracks.append(step(base,params,opt,t))
        data=torch.stack(tracks).cpu().numpy()
        assert np.isfinite(data).all()
        log.append(data)
        print('epoch',i+1,len(records),len(tracks),'loss norms',np.round(np.mean(data,0),4),round(now()-start,2),flush=True)
    np.save(dst/'loss.npy',np.stack(log))
    meta(dst/'order.json',order)
    net.save_pretrained(str(dst/'adapter'),safe_serialization=True)
    stats['wall']=now()-start
    stats['trainable']=sum(p.numel()for p in params)
    stats['order']=sha(dst/'order.json')
    stats['vram']=torch.cuda.max_memory_allocated()/2**20
    return stats

def context(view,qs,index):
    role='free'
    if view=='bank':ex=[index.chats(q)for q in qs]
    elif view=='zero':ex=[[]for q in qs]
    elif view=='fixed':ex=None
    elif view in ('plain','work','brief','check','calc','ledger','direct'):role=view;ex=None
    else:raise ValueError(view)
    return role,ex

def evaluate(a,tok,net,view,keys,questions,index,out):
    t=now()
    qs=[questions[k]for k in keys]
    role,examples=context(view,qs,index)
    windows=encode_chat(tok,qs,role,examples)
    rows=sorted(zip(keys,windows),key=lambda x:len(x[1]))
    meta_row=dict(role=role,questions=0,inp=0,gen=0,spare=0,eos=0,wall=0.,calls=0)
    for b in batches(rows,a.batch,a.toks,a.limit):
        for k,item in decode(net,tok,b,a.limit,0.):
            v=readout2(item['response'],role)
            print(json.dumps(dict(key=k,view=view,role=role,pred=v,**item),separators=(',',':')),file=out)
            meta_row['questions']+=1
            meta_row['inp']+=item['inp'];meta_row['gen']+=len(item['ids'])
            meta_row['spare']+=item['padding'];meta_row['eos']+=int(item['eos'])
        out.flush();meta_row['calls']+=1
    assert meta_row['questions']==len(keys)
    meta_row['wall']=now()-t
    print('answer',view,meta_row['gen'],meta_row['eos'],round(meta_row['wall'],2),flush=True)
    return meta_row
def entry(a):
    before=now()
    seed_all(a.seed)
    student=a.student
    f=path(a.split,'tasks')
    questions=read(f)
    keys=list(questions)[a.start:a.end]
    stamp=hashid(json.dumps(keys))
    assert keys and len(set(a.views))==len(a.views)
    src=program_path(a.source,a.mode,a.policy_seed,a.train)
    use=a.epochs>0 or 'bank'in a.views
    prefer=read(src)if use else None
    if use:
        assert prefer['mode']==a.mode and prefer['model']==a.source
        entries=prefer['bank']
        assert set(keys).isdisjoint(set(r['uid']for r in entries))
        index=Index(entries)
    else:index=None
    dst=make_run(f'student250_{student}_{a.source}_{a.mode}_{a.tag}',a,
        [__file__,*[ROOT/'src'/p for p in ('solver_data.py','solver_tools.py','solver_prompts.py','solver_chat.py',
                            'solver_collect.py','solver_bank.py')],ROOT/'env'/f'{student}.json',ROOT/'notes/250_transfer_pre.md'])
    tok,base,spec=init(student)
    print('ready',student,a.mode,len(keys),torch.cuda.get_device_name(),round(now()-before,2),flush=True)
    fit_stats={}
    if a.epochs:
        net,params=trainable(base,a.rank)
        fit_stats=fit(a,tok,base,net,params,entries,dst)
        net.eval()
        base=net.merge_and_unload(safe_merge=True)
        base.config.use_cache=True
        del net,params
        torch.cuda.empty_cache()
    base.eval()
    stats={}
    with (dst/'solutions.jsonl').open('x')as out:
        for view in a.views:stats[view]=evaluate(a,tok,base,view,keys,questions,index,out)
    stamp_files={str(p.relative_to(dst)):sha(p)for p in dst.rglob('*')if p.is_file()and p.name!='README.md'}
    meta(dst/'complete.json',dict(questions=sha(f),task_ids=stamp,bank=sha(src)if use else None,
             fit=fit_stats,views=stats,model=spec['revision'],version=torch.__version__,gpu=torch.cuda.get_device_name(),
             vram=torch.cuda.max_memory_allocated()/2**20,hashes=stamp_files,elapsed=now()-before))
    print('done',a.mode,a.source,round(now()-before,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('student',choices=('olmo1','olmo7','olmo13'))
    p.add_argument('source')
    p.add_argument('mode')
    p.add_argument('tag')
    p.add_argument('--policy_seed',type=int,default=250)
    p.add_argument('--train',default='init')
    p.add_argument('--split',default='dev')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=320)
    p.add_argument('--views',nargs='+',default=['zero','bank','fixed'])
    p.add_argument('--seed',type=int,default=250)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--lr',type=float,default=3.e-5)
    p.add_argument('--batch',type=int,default=72)
    p.add_argument('--toks',type=int,default=49152)
    p.add_argument('--limit',type=int,default=256)
    entry(p.parse_args())

