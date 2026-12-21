"""Stagewise SuperNI learner. Save the full trajectory before reading diagnostics."""
import sqlite3
from super503 import (ROOT,OUT,TRAIN,PROBE,PANEL,IDS)

from super503 import (ORDERS,TASKS,CLASS,bank,MODELS,tok,load,public,encode,target,sha,hx,put,
                      Path,files as inputs,os,sys,json)
from train500 import learn,batchcost,NS
import math
def paths():
    return [Path(__file__),*inputs(),PANEL,ROOT/'src/train500.py',ROOT/'src/lmcore.py',ROOT/'src/schoollm.py',
        ROOT/'notes/503_decode_pre.md']
def opts(m,v,o):
    assert m in MODELS and v in IDS and o in ORDERS
    return NS(m=m,v=v,o=o,k=10307,rank=8,lr=.0001,batch=16)
def name(a):return f'storage503_{a.m}_{a.v}_{a.o}'
def reader(a,d):
    from lmcore import Reader
    r=Reader(a.m,a.k,d,labels=(' no',' yes'),target='full',rank=a.rank,lr=a.lr)
    r.reset()
    return r
def data(a,tr):
    rows={};plans=[];banks={};seen=[];stats=load(PANEL)
    stream=public(TRAIN);order=ORDERS[a.o]
    assert order==stats['orders'][a.o] and len(order)==15
    def chunks(keys):
        return [keys[i:i+a.batch]for i in range(0,len(keys),a.batch)]
    for j,t in enumerate(order):
        z=stream[t];qa=encode(tr,z);ys=target(tr,z)
        block=stats['counts'][t]
        assert block[a.m]['train']==hx([qa,ys])
        keys=[]
        for r,(x,_),(y,_)in zip(z,qa,ys):
            k=r['id'];assert k not in rows
            rows[k]=(k,x,y);keys.append(k)
        assert len(keys)==100
        # A common permutation of the positions in the replay block keeps
        # prior-task identities aligned in A/B/R and E/K.
        replay=[u for b in seen for u in banks[b]]
        permutation=sorted(range(len(replay)),key=lambda i:hx([a.k,t,'replay',i]))
        new=sorted(keys,key=lambda k:hx([a.k,'new',k]))
        assert all(key in rows for key in replay)and not set(replay)&set(new)
        plans.append((t,chunks(new),chunks([replay[i]for i in permutation])))
        b=bank(t,z)
        assert block['hx']==hx(b)
        banks[t]=b[a.v];seen.append(t)
    n=sum(len(step)for _,_,part in plans for step in part)
    assert n==stats['exposure'][a.o][a.v]
    return rows,plans,banks
def validate(a,rows,plans,banks,traces):
    from schoollm import adjust
    assert len(plans)==len(traces)==15
    for i,((t,l,r),s)in enumerate(zip(plans,traces)):
        assert t==s['task']and banks[t]==s['retain']
        for what,steps in [('new',l),('extra',r)]:
            assert len(s[what])==len(steps)
            for j,(ob,keys)in enumerate(zip(s[what],steps)):
                assert keys==ob['keys']and ob['lr']==adjust(j,len(steps),a.lr)
                assert math.isfinite(ob['loss'])and math.isfinite(ob['grad'])
                assert all(ob[k]==v for k,v in batchcost([rows[u]for u in keys]).items())
def tasklist(o,s):
    assert 0<=s<=15
    return list(TASKS) if s in (0,15)else ORDERS[o][s-1:s+1]
def board(a,tr):
    x=public(PROBE);obs={};stats=load(PANEL)['counts']
    for t in TASKS:
        assert len(x[t])==24 and all(set(r)=={'id','prompt'}for r in x[t])
        p=encode(tr,x[t])
        assert hx(p)==stats[t][a.m]['probe']
        obs[t]=[(r['id'],seq)for r,(seq,n)in zip(x[t],p)]
    return obs
def groups(obs,o,s):
    for cap in (16,128):
        rows=[]
        for t in tasklist(o,s):
            if (t in CLASS or t=='task073') == (cap==16):rows.extend((t,k,x)for k,x in obs[t])
        part=[]
        for row in sorted(rows,key=lambda w:(len(w[-1]),w[1])):
            if part and (len(part)>=80 or (len(part)+1)*(len(row[-1])+cap)>40960):
                yield cap,part
                part=[]
            part.append(row)
        if part:yield cap,part
def decode(a,r,d):
    from schoollm import loadweights
    from lmcore import now
    import torch
    r.reset();r.net.eval()
    obs=board(a,r.tok);path=d/'decoded.jsonl'
    net=r.net.get_base_model();eos=r.tok.eos_token_id;pad=r.tok.pad_token_id
    assert eos==net.generation_config.eos_token_id
    cost=[];tic=now()
    with torch.inference_mode(),path.open('x')as f:
        for s in range(16):
            if s:loadweights(r,d/f'stage{s}.safetensors')
            n=0;cuts=0;calls=0
            for cap,rows in groups(obs,a.o,s):
                w=len(rows[-1][-1])
                x=[[pad]*(w-len(p))+p for _,_,p in rows];mask=[[0]*(w-len(p))+[1]*len(p)for _,_,p in rows]
                y=net.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),
                    use_cache=True,do_sample=False,num_beams=1,max_new_tokens=cap,eos_token_id=eos,pad_token_id=pad,
                    return_dict_in_generate=False)
                for (t,k,p),out in zip(rows,y[:,w:].cpu().tolist()):
                    stop=eos in out
                    z=out[:out.index(eos)+1]if stop else out
                    assert 1<=len(z)<=cap and (stop or len(z)==cap)
                    cuts+=int(not stop);n+=len(z);calls+=1
                    print(json.dumps((s,t,k,len(p),z),separators=(',',':')),file=f)
                f.flush()
            assert calls==len(tasklist(a.o,s))*24
            cost.append(dict(stage=s,tokens=n,capped=cuts,calls=calls))
            print('read',s,n,cuts,round(now()-tic,1),flush=True)
    return dict(gen=sha(path),log=cost,wall=now()-tic)
def run(*args):
    import torch
    from lmcore import make_run,now,meta
    from schoollm import save,verify
    torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
    start=now();a=opts(*args);d=make_run(name(a),a,paths())
    r=reader(a,d);rows,plans,banks=data(a,r.tok)
    verify(r,[rows[k]for k in plans[0][1][0]])
    trace=[];tic=now()
    for i,(t,new,past)in enumerate(plans):
        left=learn(r,rows,new,a);right=learn(r,rows,past,a)
        w=save(r,d/f'stage{i+1}.safetensors')
        trace.append(dict(task=t,new=left,extra=right,retain=banks[t],weights=w))
        print('train',i+1,t,len(left),len(right),round(now()-tic,1),w[:12],flush=True)
    validate(a,rows,plans,banks,trace)
    budget=dict(plan=hx(plans),trace=put(d/'trace.json',trace),split=sha(PANEL),train=now()-tic,
                peak=torch.cuda.max_memory_allocated()/2**20)
    receipt=put(d/'trained.json',budget)
    results=decode(a,r,d)
    info=dict(receipt=receipt,read=results,job=os.environ['SLURM_JOB_ID'],wall=now()-start,
              peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',info)
    print('done',info['wall'],flush=True)
if __name__=='__main__':
    os.umask(0o077)
    run(*sys.argv[1:])
