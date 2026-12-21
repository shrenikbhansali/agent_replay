"""A dedicated calculator-writing skill learned only from verified tool trajectories."""
import gc,json,argparse,hashlib
import numpy as np,torch
from lmcore import make_run,now,seed_all,meta
from solver_data import ROOT,path,sha,read,hashid
from solver_tools import calculator
from solver_prompts import ROLES
from solver_chat import encode_chat,readout2
from solver_compile import file
from solver_bank import Index
from solver_collect import init,batches,decode
from solver_student import trainable,pack,step

def records(tok,bank,role='calc'):
    srcs=encode_chat(tok,[x['q']for x in bank],role,[[]for _ in bank])
    tgts=tok([x['text']for x in bank],add_special_tokens=False).input_ids
    rows=[]
    for x,p,t in zip(bank,srcs,tgts):
        assert len(t)>0 and tok.eos_token_id not in t
        assert len(p)+len(t)<1024
        if role=='calc':
            assert x['pred'] is not None and readout2(x['text'],role)==x['pred']
        rows.append((x['uid'],p,t+[tok.eos_token_id]))
    return rows
def adapt(base,net,params,tok,dataset,order,bs,lr,opt=None):
    begin=now()
    if opt is None:opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01,fused=True)
    net.train()
    loss=[];toks=0;lengths=0;padded=0
    for j in range(0,len(order),bs):
        batch=[dataset[i]for i in order[j:j+bs]]
        x=pack(tok,batch)
        loss.append(step(base,params,opt,x))
        toks+=x[4].numel()
        lengths+=sum(len(p)+len(t)for uid,p,t in batch)
        padded+=x[0].numel()+len(batch)
    vals=torch.stack(loss).cpu().numpy()
    assert np.isfinite(vals).all()
    stats=dict(rows=len(order),distinct=len(set(order)),source=len(dataset),steps=len(loss),targets=toks,
             tokens=lengths,padded=padded,elapsed=now()-begin,vram=torch.cuda.max_memory_allocated()/2**20)
    return stats,vals,opt

def prompts(view,role,index,qs):
    if view in ('zero','raw'):return [[]for _ in qs]
    if view in ('fixed','shown'):return None
    if view in ('bank','memory'):return [index.chats(q)for q in qs]
    raise ValueError(view)
def grade_inputs(a,base,tok,view,keys,questions,index,out,role='calc'):
    start=now()
    qs=[questions[k]for k in keys]
    examples=prompts(view,role,index,qs)
    inputs=encode_chat(tok,qs,role,examples)
    rows=sorted(zip(keys,inputs),key=lambda x:len(x[1]))
    stats=dict(n=0,inp=0,gen=0,spare=0,parse=0,closed=0,wall=0.)
    for b in batches(rows,a.batch,a.toks,a.limit):
        for k,item in decode(base,tok,b,a.limit):
            val=readout2(item['response'],role)
            record=dict(key=k,view=view,role=role,pred=val,**item)
            print(json.dumps(record,separators=(',',':')),file=out)
            stats['n']+=1;stats['inp']+=item['inp'];stats['gen']+=len(item['ids'])
            stats['spare']+=item['padding'];stats['parse']+=int(val is not None);stats['closed']+=int(item['eos'])
        out.flush()
    assert stats['n']==len(keys)
    stats['wall']=now()-start
    print('view',view,len(keys),stats['parse'],stats['gen'],round(stats['wall'],1),flush=True)
    return stats

def entry(a):
    start=now()
    seed_all(a.seed)
    source=file(a.source,a.mode,a.policy_seed,a.train)
    d=read(source)
    assert d['mode']==a.mode and d['model']==a.source
    bank=d['bank']
    if a.take:
        assert a.take<=len(bank)
        bank=sorted(bank,key=lambda v:hashid(f'cut/{a.seed}/'+v['uid']))[:a.take]
    index=Index(bank)
    f=path(a.split,'tasks')
    qs=read(f)
    keys=list(qs)[a.start:a.end]
    assert keys and set(keys).isdisjoint(x['uid']for x in bank)
    tag=f'command253_{a.student}_{a.source}_{a.mode}_{a.tag}_{a.seed}'
    files=[__file__,*[ROOT/'src'/q for q in ['solver_data.py','solver_prompts.py','solver_chat.py','solver_bank.py',
                'solver_tools.py','solver_collect.py','solver_compile.py','solver_student.py']],
            ROOT/'notes/253_command_pre.md',ROOT/'env'/f'{a.student}.json']
    dst=make_run(tag,a,files)
    tok,base,spec=init(a.student)
    print('ready',a.student,a.source,a.mode,len(bank),len(keys),torch.cuda.get_device_name(),round(now()-start,2),flush=True)
    stats={};training={}
    with (dst/'solutions.jsonl').open('x')as out:
        if a.baseline:
            for view in ('raw','shown'):
                stats[view]=grade_inputs(a,base,tok,view,keys,qs,index,out)
        if not a.no_memory:
            stats['memory']=grade_inputs(a,base,tok,'memory',keys,qs,index,out)
        if a.steps:
            seed_all(a.seed)
            net,params=trainable(base,a.rank)
            dataset=records(tok,bank)
            ids=np.random.default_rng(a.seed).integers(len(dataset),size=a.bs*a.steps)
            training,loss,opt=adapt(base,net,params,tok,dataset,ids,a.bs,a.lr)
            np.save(dst/'loss.npy',loss)
            meta(dst/'order.json',[dataset[i][0]for i in ids])
            net.save_pretrained(str(dst/'adapter'),safe_serialization=True)
            print('adapt',a.mode,training,'loss',round(float(loss[:,0].mean()),4),flush=True)
            net.eval()
            base=net.merge_and_unload(safe_merge=True)
            base.config.use_cache=True
            del net,params,opt
            torch.cuda.empty_cache()
            base.eval()
            for view in a.views:
                stats[view]=grade_inputs(a,base,tok,view,keys,qs,index,out)
    stamp_files={str(p.relative_to(dst)):sha(p) for p in dst.rglob('*')if p.is_file()and p.name!='README.md'}
    meta(dst/'complete.json',dict(hashes=stamp_files,bank=sha(source),questions=sha(f),fit=training,views=stats,
         model=spec['revision'],torch=torch.__version__,gpu=torch.cuda.get_device_name(),elapsed=now()-start,
         vram=torch.cuda.max_memory_allocated()/2**20))
    print('done',a.student,a.source,a.mode,a.seed,round(now()-start,1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('student',choices=['olmo1','olmo7','olmo13'])
    p.add_argument('source')
    p.add_argument('mode')
    p.add_argument('tag')
    p.add_argument('--split',default='dev')
    p.add_argument('--train',default='init')
    p.add_argument('--policy_seed',type=int,default=250)
    p.add_argument('--seed',type=int,default=253)
    p.add_argument('--steps',type=int,default=80)
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--lr',type=float,default=3.e-5)
    p.add_argument('--batch',type=int,default=88)
    p.add_argument('--toks',type=int,default=45056)
    p.add_argument('--limit',type=int,default=64)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=320)
    p.add_argument('--take',type=int,default=0)
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--no_memory',action='store_true')
    p.add_argument('--views',nargs='+',default=['zero','bank','fixed'],choices=['zero','bank','fixed'])
    entry(p.parse_args())

