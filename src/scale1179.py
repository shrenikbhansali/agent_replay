"""Paired ALFWorld practice on one accelerator with an explicit adapter reset."""
import sqlite3,sys,os,json,contextlib,time,gc
from pathlib import Path
import credit1175 as c
from credit1175 import s,h,st,l,u,ROOT,sha,hx,read,load,put
sys.path.insert(0,str(ROOT/'jobs'))
import checkpoint1179 as stage
PLAN=ROOT/'notes/1179_pre.md'
OUT=ROOT/'results/program/1179'
ARMS=('never','always','mix')
def pins(m):
    files=[Path(__file__),Path(stage.__file__),Path(c.__file__),Path(u.__file__),Path(c.p.__file__),
           Path(st.__file__),st.LOCK,PLAN]
    return dict(s.pins(m,'memory'),**{str(f.relative_to(ROOT)):sha(f)for f in files})
def cfg(m):
    if m in stage.PINS:stage.local_check(m)
    l.MODELS=tuple(set(l.MODELS+(m,)))
    if m=='q314':
        def chat(tk,p):
            return tk.apply_chat_template(l.messages(p),tokenize=False,add_generation_prompt=True,enable_thinking=False)
        l.chat=chat
def check_tokenizer(m,tk):
    if m in stage.PINS:
        assert tk.eos_token_id==tk.convert_tokens_to_ids('<|im_end|>')
        assert ('<think>'in l.chat(tk,'Test'))==(m=='q314')
def initial(r):
    from peft import get_peft_model_state_dict
    return {k:v.detach().cpu().clone()for k,v in get_peft_model_state_dict(r.net).items()}
def restore(r,base,seed):
    from peft import set_peft_model_state_dict
    import torch,random,numpy
    torch.manual_seed(seed);random.seed(seed);numpy.random.seed(seed)
    status=set_peft_model_state_dict(r.net,base)
    assert not status.unexpected_keys
    r.net.eval()
    gc.collect();torch.cuda.empty_cache()
def compare(args,job,check):
    model,seed=args;seed=int(seed)
    assert model in (*stage.PINS,'o332')
    cfg(model)
    path=OUT/job
    probe=h.panels()['probe'];stream,lock=st.design();assert lock==load(st.LOCK)
    start=time.monotonic();cl=pins(model)
    files=['environment.json']
    if check:
        prev=load(path/'complete.json')
        assert prev['args']==args and prev['job']==job and prev['pins']==cl
        assert all(sha(path/f)==val for f,val in prev['digests'].items())
        state=prev['state'];tk=l.c.get_tokenizer(model);r=None
    else:path.mkdir(parents=True)
    setup=contextlib.nullcontext() if check else stage.stage(model)
    with setup as where:
        if not check:
            old=l.ROOT;l.ROOT=where
            try:r=l.init(model,seed,path)
            finally:l.ROOT=old
            tk=r.tok
            if model!='o332':r.budget=4096 if model=='q257'else 3072
            base=initial(r);state=dict(initial=u.adapter_digest(r))
        check_tokenizer(model,tk)
        env=load(path/'environment.json')
        assert env['model']==model and env['seed']==seed and env['base']==load(ROOT/'env'/(model+'.json'))
        assert 'H200'in env['device']
        metrics={};training={}
        for arm in ARMS:
            if not check:
                restore(r,base,seed)
                assert u.adapter_digest(r)==state['initial']
            xs,ds=c.dataset(tk,seed,'memory','memory',arm)
            training[arm]=ds
            name=arm+'_bill.json';files.append(name)
            if check:bill=load(path/name)
            else:
                print('practice',arm,ds['stats'],round(time.monotonic()-start,1),flush=True)
                bill=l.train(r,xs);put(path/name,bill)
                state[arm]=u.adapter_digest(r);assert state['initial']!=state[arm]
            l.checkbill(bill,xs);assert bill['lr']==.0001
            assert ds['stats']['n']==1776 and ds['labels']==training['never']['labels']
            for group,keys in [('probe',probe),('stream',stream)]:
                for view in ('none','cue'):
                    label='_'.join([arm,group,view])
                    metrics[label]=u.deploy(path,label,keys,view,r,tk)
                    files.append(label+'.jsonl')
                    if not check:assert u.adapter_digest(r)==state[arm]
            print('done',model,arm,round(time.monotonic()-start,1),flush=True)
    assert pins(model)==cl and len(set(state.values()))==4
    rec=dict(job=job,args=args,device=env['device'],training=training,state=state,pins=cl,metrics=metrics,
             digests={k:sha(path/k)for k in files})
    if check:
        assert rec==prev and job!=os.environ['SLURM_JOB_ID']
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='preflight':
        for m in sys.argv[2:]:
            cfg(m);tk=l.c.get_tokenizer(m);check_tokenizer(m,tk)
            for arm in ('never','always'):
                _,ds=c.dataset(tk,115401,'memory','memory',arm)
                print(m,arm,ds['stats'],flush=True)
    else:
        assert mode in ('run','check')
        compare(sys.argv[3:]if mode=='check'else sys.argv[2:],sys.argv[2]if mode=='check'else os.environ['SLURM_JOB_ID'],mode=='check')
