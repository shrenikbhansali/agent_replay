"""Guarded collection on new BabyAI layouts. No official episodes or progress targets."""
import sqlite3
from world505 import (ROOT,os,sys,Path,tempfile,unpack,base,check,pilot,Floor,random,pins,hx,
                      sha,put,json,warnings,contextlib,io,ordered)
import string,time,math,collections,statistics
from types import SimpleNamespace as NS
HERE=ROOT/'results/program/507'
DOC=ROOT/'notes/507_pre.md'
LABELS=string.ascii_uppercase
MODELS=('olmo1','olmo7','zd','olmo13')
CAP=12
BLOCK=112
VIEWS=ROOT/'results/program/505/grid.json'
def sources():
    return [Path(__file__),DOC,VIEWS,ROOT/'src/trace499.py',*[ROOT/k for k in pins()]]
def commitments():
    return {str(k.relative_to(ROOT)):sha(k)for k in sources()}
def episodes(guard):
    return [(t,s)for s in range(12100,12116)for t in guard['seeds']]
@contextlib.contextmanager
def world():
    with tempfile.TemporaryDirectory()as tmp,warnings.catch_warnings():
        warnings.simplefilter('ignore')
        unpack(tmp);g=pilot();cls,z=ordered()
        assert set(g['seeds'])==set(z.values())
        assert json.loads(VIEWS.read_text())['pins']==pins()
        yield g,cls
def table(m):
    assert m in MODELS
    return [s if m=='zd'else ' '+s for s in LABELS]
def choices(goal,obs,menu,past):
    options=[c for c in menu if c!='check available actions']
    key=hx([goal,obs,past])
    assert options and len(set(options))==len(options)
    return sorted(options,key=lambda x:hx([key,x]))[:26],len(options)
def control(choices,obs,seen,method):
    assert method in ('N','F')
    if method=='F':
        allowed=[i for i,c in enumerate(choices) if (obs,c)not in seen or c in ('turn right','turn left','move forward')]
        if allowed:return allowed
    return list(range(len(choices)))
def prompt(goal,obs,cmds,options,memory=''):
    z=('You control a robot. Complete the mission with as few moves as possible. '
       'The view is relative to your current position and changes when you turn. '
       'If the target is out of sight you may need to look in another direction. '
       'Choose a single available action. Give just the corresponding letter.')
    if memory:z+='\n'+memory.strip()
    z+='\nMission: '+goal+'\nActions so far: '+(' -> '.join(cmds)if cmds else 'none')
    z+='\nCurrent view: '+obs.strip()+'\nAvailable actions:\n'
    z+='\n'.join(LABELS[i]+'. '+s for i,s in enumerate(options))
    return z+'\nMission: '+goal
def render(tr,text):
    return tr.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True).rstrip()+'\nAction:'
def suffix(tr,m,ids):
    for sample in ('Go to green ball','The door is open.'):
        p=render(tr,sample)
        a=tr.encode(p,add_special_tokens=False)
        for c,i in zip(LABELS,ids):
            v=tr.encode(p+' '+c,add_special_tokens=False)
            assert a+[i]==v,(m,c,a[-3:],i,v[-3:])
def read_actor(m,out,seed,rate):
    from lmcore import Reader
    r=Reader(m,seed,out,labels=table(m),target='full',rank=8,lr=rate)
    suffix(r.tok,m,r.ids)
    r.reset();r.net.eval()
    return r
def score(actor,texts,cap=24576):
    import torch
    if not texts:return []
    tr=actor.tok;actor.net.eval()
    encoded=tr([render(tr,z) for z in texts],add_special_tokens=False,return_attention_mask=False).input_ids
    order=sorted(range(len(texts)),key=lambda i:len(encoded[i]))
    def parts():
        b=[]
        for i in order:
            w=((len(encoded[i])+7)//8)*8
            assert 0<w<=min(3500,actor.net.config.max_position_embeddings)
            if b and (len(b)+1)*w>cap:yield b;b=[]
            b.append(i)
        if b:yield b
    answers=[None]*len(texts)
    with torch.inference_mode():
        for b in parts():
            width=((len(encoded[b[-1]])+7)//8)*8
            x=[encoded[k]+[tr.pad_token_id]*(width-len(encoded[k])) for k in b];ls=[len(encoded[k]) for k in b]
            data=(torch.tensor(x,device='cuda'),torch.tensor(ls,device='cuda')-1,sum(ls))
            out=actor.logits(data).cpu().tolist()
            for k,v,u in zip(b,out,ls):answers[k]=dict(tokens=u,padded=width,logits=v)
    return answers
class Game:
    def __init__(self,t,s,g,cls):
        self.env=Floor(t,s,g,cls)
        self.t=t;self.s=s;self.cmds=[];self.seen=set();self.logs=[]
    def observe(self,method,memory=''):
        goal,obs,menu=self.env.state()
        opts,total=choices(goal,obs,menu,self.cmds)
        ok=control(opts,obs,self.seen,method)
        msg=prompt(goal,obs,self.cmds,opts,memory)
        return dict(obs=obs,menu=opts,total=total,allowed=ok,msg=hx(msg)),msg
    def move(self,state,idx,rec):
        assert idx in state['allowed']
        cmd=state['menu'][idx]
        self.cmds.append(cmd);self.seen.add((state['obs'],cmd))
        info=self.env.step(cmd)
        self.logs.append(dict(state=state,choice=idx,action=cmd,info=info,read=rec))
    def ended(self):return self.env.done or len(self.logs)>=CAP
    def finish(self):
        assert self.ended()
        e=self.env;e.close()
        return dict(level=self.t,seed=self.s,goal=e.goal,steps=self.logs,native=e.steps,score=e.score,
                    terminal=e.terminal,truncated=e.truncated,success=int(e.score>0))
def decide(state,row):
    if not row:
        return min(state['allowed'],key=lambda j:hx([state['msg'],'random',j]))
    assert len(row['logits'])==len(LABELS)and all(map(math.isfinite,row['logits']))
    return max(state['allowed'],key=lambda j:row['logits'][j])
def batch(tasks,g,cls,mode,model):
    env=[Game(t,s,g,cls)for t,s in tasks]
    for step in range(CAP):
        active=[game for game in env if not game.ended()]
        if not active:break
        states,messages=zip(*(game.observe(mode)for game in active))
        rows=score(model,messages)if model else [None]*len(active)
        for game,state,row in zip(active,states,rows):
            action=decide(state,row);game.move(state,action,row)
    return [x.finish()for x in env]
def collect(out,model,g,cls,modes):
    keys=episodes(g)
    result={}
    with (out/'decisions.jsonl').open('x')as fp:
        start=time.monotonic()
        for mode in modes:
            for j in range(0,len(keys),BLOCK):
                entries=batch(keys[j:j+BLOCK],g,cls,mode,model)
                for e in entries:print(json.dumps([mode,e],separators=(',',':'),allow_nan=False),file=fp)
                fp.flush()
                print('block',mode,j,len(entries),sum(len(e['steps'])for e in entries),round(time.monotonic()-start,1),flush=True)
    return dict(pins=commitments(),source=sha(out/'decisions.jsonl'),job=os.environ['SLURM_JOB_ID'],modes=modes,
                count=len(keys),seconds=time.monotonic()-start)
def main(m):
    start=time.monotonic()
    if m=='hash':
        out=HERE/'hash';out.mkdir(exist_ok=False,parents=True);model=None
    else:
        from lmcore import make_run
        import torch
        torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
        a=NS(m=m,k=10507,lr=.00005)
        out=make_run('grid507_'+m,a,sources())
        model=read_actor(m,out,a.k,a.lr)
        model.verify(model.encode([render(model.tok,'Choose an action.')]))
    with world()as(g,cls):
        result=collect(out,model,g,cls,['N','F'] if model else ['N'])
    if model:result.update(counter=model.counts,peak=torch.cuda.max_memory_allocated()/2**20)
    result.update(model=m,wall=time.monotonic()-start)
    print('done',put(out/'complete.json',result))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
