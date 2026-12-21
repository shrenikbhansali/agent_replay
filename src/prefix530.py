"""A syntax-only guard with a public-action-dependent assistant prefix."""
import sqlite3
import open527 as base
from open527 import (Path,ROOT,sha,hx,put,json,os,sys,load,greedy,actor,NS,time,proofs,shop,goals,CAP,collections)
from generate526 import chat
PLAN=ROOT/'notes/530_pre.md';OUT=ROOT/'results/program/530'
def name(m):return 'prefix530_'+m
def files():return [Path(__file__),PLAN,*base.files()]
def head(state):return 'search['if state[1]['has_search_bar']else 'click['
class Input:
    def __init__(self,tr):self.tr=tr
    def __getattr__(self,k):return getattr(self.tr,k)
    def __len__(self):return len(self.tr)
    def apply_chat_template(self,turns,**opts):
        text,prefix=turns[0]['content']
        assert prefix in ('search[','click[')
        return self.tr.apply_chat_template([dict(role='user',content=text)],**opts)+prefix
def message(tr,goal,state,hist):
    msg,meta=base.message(tr.tr,goal,state,hist)
    return (msg,head(state)),meta
def decide(raw,state):
    s=raw.split(']')[0].split('\n')[0].strip()
    text=head(state)+s+']'
    return (*base.issue(text,state[1]),int(']'not in raw.split('\n')[0]))
def batch(w,tr,block,agent):
    init=w.start(list(block));past=[[]for _ in init]
    first=list(map(hx,init));state=init.copy()
    for t in range(CAP):
        need={i:message(tr,q,state[i],past[i])for i,q in enumerate(block.values())if not state[i][-1]}
        if not need:break
        got=agent({i:d[0]for i,d in need.items()},t)
        assert set(got)==set(need)
        actions={}
        for i,(msg,meta)in need.items():
            rec=got[i]
            c,k,closed=decide(base.decoded(tr,rec),state[i])
            line=dict(input=hx(msg),**meta,rec=rec,cmd=c,kind=k,prefix=msg[1],close=closed)
            actions[i]=c;past[i].append(line)
        for i,y in w.step(actions).items():
            past[i][-1].update(after=hx(y),same=int(state[i][:2]==y[:2]),reward=y[2],end=y[3])
            if y[3]:assert past[i][-1]['cmd']=='click[buy now]'
            state[i]=y
    return [dict(first=x,history=h,reward=s[2],done=s[3])for x,h,s in zip(first,past,state)]
def run(m):
    import torch
    from lmcore import make_run
    torch.set_num_threads(1);torch.backends.cuda.enable_cudnn_sdp(False)
    assert m in ('olmo7','zd')
    tic=time.monotonic();a=NS(m=m,seed=10527,tag='bank',limit=32)
    d=make_run(name(m),a,files());r=actor(m,d,a.seed);r.tok=Input(r.tok)
    target=goals();assert len(target)==384
    base.batch=batch
    with shop()as w:n=base.play(w,target,r.tok,d/'history.jsonl',lambda msgs,t:greedy(r,msgs,cap=a.limit))
    assert w.summary['n']==len(target)and w.summary['actions']==n
    print('done',put(d/'complete.json',dict(model=m,job=os.environ['SLURM_JOB_ID'],pins=proofs(),
          order=hx(list(target)),source=sha(d/'history.jsonl'),server=w.summary,seconds=time.monotonic()-tic,
          peak=torch.cuda.max_memory_allocated()/2**20)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

