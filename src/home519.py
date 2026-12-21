"""Live ALFWorld actors. Legal menu or a location choice inside the same static procedure."""
import sqlite3
from procedure519 import (BASE,Path,ROOT,PLAN,os,json,sys,sha,hx,put,materials,hashes,panels,collect,Attempt,
                         LIMIT,pool,parts,mission,visible)
from grid507 import MODELS,render,score,math,NS,time
from alphabet517 import KEYS,pins as alphabet_check
ALPHA=json.loads(KEYS.read_text())
LABELS=ALPHA['names']
def scripts():
    return [Path(__file__),ROOT/'src/lmcore.py',ROOT/'src/grid507.py',ROOT/'src/alphabet517.py',*materials()]
def name(m,mode):return 'home519_'+m+'_'+mode
def choices(m):return [v if m=='zd'else ' '+v for v in LABELS]
def actor(m,d,k=10519,lr=.00005):
    from lmcore import Reader
    assert m in MODELS and ALPHA['pins']==alphabet_check()
    r=Reader(m,k,d,labels=choices(m),target='full',rank=8,lr=lr)
    assert ALPHA['ids'][m]==r.ids
    r.reset();r.net.eval()
    r.verify(r.encode([render(r.tok,'Choose a command.')]))
    return r
def filter_moves(g,menu):
    text,opts,_=g.state
    chosen=set()
    tag=hx(g.state)
    for cmd,old,ok,response,_,done in reversed(g.moves):
        if old==tag:chosen.add(cmd)
        if ok and not response.startswith('Nothing happens.') and cmd.startswith(('take ','move ','open ','close ','clean ','cool ','heat ','use ','put ')):break
    left=[i for i,c in enumerate(menu)if c not in chosen]
    return left or list(range(len(menu)))
def query(g):
    obs,opts,done=g.state
    assert not done
    past=[x[0] for x in g.moves]
    if g.mode=='direct':
        msg=('You are in a household game. Finish the task in as few commands as possible. The commands act immediately. '
             'Inspect likely places and open closed containers. Take the requested item before moving or treating it. '
             'For heat, cool or clean use a microwave, fridge or sink respectively. For light, hold the object and use a lamp. '
             'Do not repeat commands that do nothing. Choose exactly one code for the next command.')
        menu=opts;part='direct'
        msg+='\nTask: '+g.goal+'\nCommands issued: '+(' | '.join(past)if past else 'none')
        if len(g.moves)>=2:msg+='\nPrevious observation: '+g.moves[-2][3].strip()[-700:]
        msg+='\nCurrent observation: '+obs.strip()[-1900:]+'\nAvailable commands:\n'
    else:
        assert g.mode=='search'and g.event['kind']=='loc'
        part='search';item=g.event['item'];menu=g.event['options']
        msg=('A household robot needs to find an object. Choose the most likely uninspected place to find it. '
             'The robot will open the container if necessary. Predict where the object is now, before the task is done. '
             'Reply with just the code for the next place to inspect.')
        msg+='\nRequested task: '+g.goal+'\nObject to find: '+item
        msg+='\nPlaces checked: '+(', '.join(g.script.checked)or 'none')+'\nAvailable places:\n'
    assert len(set(menu))==len(menu)and 0<len(menu)<=len(LABELS)
    seed=hx([g.goal,obs,past])
    opts=sorted(menu,key=lambda c:hx([seed,c]))
    available=filter_moves(g,opts)if g.mode=='direct'else list(range(len(opts)))
    msg+='\n'.join(LABELS[i]+'. '+k for i,k in enumerate(opts))
    msg+=('\nTask: '+g.goal if g.mode=='direct'else '\nFind: '+item)
    return dict(kind=part,options=opts,legal=available,digest=hx(msg)),msg
def answer(info,rec):
    z=rec['logits'];ix=info['legal']
    assert len(z)==len(info['options'])and all(map(math.isfinite,z))and ix
    j=max(ix,key=lambda i:z[i])
    return dict(action=info['options'][j],index=j,digest=hx(info),rec=rec)
def reader(r):
    def play(need):
        if not need:return {}
        plans,messages=zip(*(query(g)for g in need.values()))
        scores=score(r,list(messages),cap=18432)
        batch={}
        for i,p,x in zip(need,plans,scores):
            n=len(p['options'])
            x['logits']=x['logits'][:n];batch[i]=answer(p,x)
        return batch
    return play
def run(m,v):
    import torch
    from lmcore import make_run
    torch.set_num_threads(1);torch.backends.cuda.enable_cudnn_sdp(False)
    assert v in ('direct','search')
    keys=panels()['bank']
    assert len(keys)==120
    t=time.monotonic();a=NS(m=m,mode=v,tag='bank',seed=10519,lr=.00005)
    d=make_run(name(m,v),a,scripts());r=actor(m,d,a.seed,a.lr)
    rep=collect(keys,d,[v],reader(r))
    print('done',put(d/'complete.json',dict(**rep,pins=hashes(),counts=r.counts,peak=torch.cuda.max_memory_allocated()/2**20,
      total=time.monotonic()-t,model=m,mode=v)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
