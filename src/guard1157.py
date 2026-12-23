"""Deploy the same ALFWorld weights under legal-command decoding and a public loop guard."""
import sqlite3,os,sys,json,time,functools
import student1154 as s
from student1154 import ROOT,Path,put,hx,sha,h
OUT=ROOT/'results/program/1157'
def pins(m):
    paths=[Path(__file__).resolve(),ROOT/'notes/1157_pre.md']
    return dict(s.pins(m,'base'),**{str(x.relative_to(ROOT)):sha(x)for x in paths})
@functools.lru_cache(maxsize=40000)
def command(tk,c):
    import cx937
    y=cx937.encode(tk,c)
    assert tk.eos_token_id not in y and len(y)<s.CAP and cx937.decoded(tk,y)==c
    return tuple(y+[tk.eos_token_id])
def constrained(r,seqs,menus):
    import torch
    import cxlearn938 as l
    def decode(group):
        width=max(len(seqs[i])for i in group)
        tokens=[{command(r.tok,c)for c in menus[i]}for i in group]
        answers=[[]for _ in group]
        pad=r.tok.pad_token_id
        ip=torch.tensor([[pad]*(width-len(seqs[i]))+seqs[i]for i in group],device='cuda')
        mask=torch.tensor([[0]*(width-len(seqs[i]))+[1]*len(seqs[i])for i in group],device='cuda')
        pos=(mask.long().cumsum(1)-1).masked_fill_(mask==0,1)
        past=None
        for t in range(s.CAP):
            fixed=[len(v)==1 for v in tokens]
            if all(fixed):break
            y=r.decoder(input_ids=ip,attention_mask=mask,position_ids=pos,past_key_values=past,use_cache=True,return_dict=True)
            past=y.past_key_values
            assert past is not None
            scores=l.readout(r,y.last_hidden_state[:,-1,:])
            eligible=[sorted({z[t] for z in v}) if not fixed[j]else [pad]for j,v in enumerate(tokens)]
            w=max(map(len,eligible))
            pick=torch.tensor([k+[k[0]]*(w-len(k))for k in eligible],device='cuda')
            ip=pick.gather(1,scores.gather(1,pick).argmax(1,keepdim=True))
            for j,nextid in enumerate(ip.flatten().tolist()):
                if not fixed[j]:
                    tokens[j]={x for x in tokens[j]if x[t]==nextid}
                    assert tokens[j]
            mask=torch.cat([mask,torch.ones_like(ip)],dim=-1)
            pos=pos[:,-1:]+1
        assert all(len(v)==1 for v in tokens)
        return [list(next(iter(v)))for v in tokens]
    order=sorted(range(len(seqs)),key=lambda i:len(seqs[i]))
    results=[None]*len(seqs)
    r.net.eval()
    with torch.inference_mode():
        while order:
            b=len(order)
            while b>1 and b*len(seqs[order[b-1]])>28000:b-=1
            group=order[:b];order=order[b:]
            for i,y in zip(group,decode(group),strict=True):results[i]=y
    return results
def play(env,keys,tk,r,support,mode,expected):
    state=env.reset(keys);intro=[x[0]for x in state.values()]
    traces=[[]for _ in keys];hist=[[]for _ in keys]
    for turn in range(50):
        active=[i for i,y in state.items()if not y[-1]]
        if not active:break
        _,xs=s.prompts(tk,[(intro[i],hist[i],state[i][1])for i in active],support)
        menus=[]
        for i in active:
            start=hx(state[i])
            past={t['cmd']for t in traces[i]if t['before']==start}if mode=='guard'else set()
            menu=state[i][1]
            menus.append([v for v in menu if v not in past]or menu)
        ys=([expected[i]['steps'][turn]['ids']for i in active]if expected is not None else constrained(r,xs,menus))
        acts={i:s.action(tk,z)for i,z in zip(active,ys,strict=True)}
        for i,z,menu in zip(active,ys,menus,strict=True):
            assert acts[i]in menu and list(command(tk,acts[i]))==z
        nxt=env.step(acts)
        for i,x,z,menu in zip(active,xs,ys,menus,strict=True):
            c=acts[i];hist[i].append((c,nxt[i][0]))
            traces[i].append(dict(prompt=hx(x),tokens=len(x),before=hx(state[i]),ids=z,cmd=c,legal=True,after=hx(nxt[i]),
                blocked=len(state[i][1])-len(menu)))
            state[i]=nxt[i]
    return [dict(key=hx(k),family=h.parts(k)[0],room=h.parts(k)[1],win=bool(state[i][-1]),steps=traces[i])for i,k in enumerate(keys)]
def load_weights(r,parent):
    import torch
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict,get_peft_model_state_dict
    trained=load_file(str(s.OUT/parent/'adapter.safetensors'))
    status=set_peft_model_state_dict(r.net,trained)
    assert not status.unexpected_keys
    check=get_peft_model_state_dict(r.net)
    assert set(trained)==set(check)and all(torch.equal(v.cpu(),trained[k])for k,v in check.items())
    r.net.eval()
def run(args,job,check):
    import cxlearn938 as l
    start=time.monotonic()
    m,parent,mode,support,n=args
    assert m in s.MODELS and mode in ('legal','guard','free')and support in ('none','cue')and 0<int(n)<=120
    path=OUT/job;keys=h.panels()['probe'][:int(n)]
    seed=115401;source={};arm='base'
    if parent!='base':
        d=s.OUT/parent
        conf=json.loads((d/'environment.json').read_text())
        seed=conf['seed']
        assert conf['model']==m
        source=dict(adapter=sha(d/'adapter.safetensors'),env=sha(d/'environment.json'))
        if check:
            ref=json.loads((d/'complete.json').read_text())
            assert ref['digests']['adapter.safetensors']==source['adapter'] and ref['args'][0]==m
    if not check:
        path.mkdir(parents=True)
        l.MODELS=tuple(set(l.MODELS+s.MODELS))
        r=l.init(m,seed,path);tk=r.tok
        if parent!='base':
            assert json.loads((path/'environment.json').read_text())['device']==conf['device']
            load_weights(r,parent)
    else:
        r=None;tk=l.c.get_tokenizer(m)
        expected=[json.loads(x)for x in(path/'trace.jsonl').read_text().splitlines()]
        assert len(expected)==len(keys)
    results=[]
    with h.pool(3,keys)as env,(path/'trace.jsonl').open('r'if check else'x')as f:
        for j in range(0,len(keys),40):
            part=keys[j:j+40];prev=expected[j:j+40]if check else None
            if mode=='free':rows=s.batch(env,part,tk,support,r,prev)
            else:rows=play(env,part,tk,r,support,mode,prev)
            if check:assert rows==prev
            else:
                for row in rows:print(json.dumps(row,separators=(',',':')),file=f)
                f.flush()
            results.extend(rows)
            print('checked'if check else'live',job,args,s.metrics(results),round(time.monotonic()-start,1))
    rec=dict(job=job,args=args,pins=pins(m),source=source,metrics=s.metrics(results),
             digests={k:sha(path/k)for k in ('environment.json','trace.jsonl')})
    if check:
        assert rec==json.loads((path/'complete.json').read_text())
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
if __name__=='__main__':
    if sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
