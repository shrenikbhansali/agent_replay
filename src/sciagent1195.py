"""Learn complete ScienceWorld trajectories and evaluate free-text actions in the live simulator."""
import sqlite3,sys,os,time,random
from pathlib import Path
import env1195 as e
import cxlearn938 as l
from env1195 import ROOT,sha,put,hx,load,freeze,mem,sw,OUT
from successor1168 import adapter_digest
SYSTEM=('Play ScienceWorld. Complete the task in at most 100 commands. Use exact object descriptions. '
        'Rooms connect through doors. You can look around, open door to hallway, go to hallway, open drawer, '
        'pick up spoon, focus on spoon in inventory, move spoon to red box, activate sink, examine box, '
        'use thermometer on water, or wait. If asked to disambiguate, type the number. '
        'Output one next command with no other text.')
CAP=64
def configure(m):
    assert m in ('o37','qwen3','phi14')
    l.MODELS=tuple(sorted(set(l.MODELS+(m,))))
    if m=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
def pins(m):
    files=[Path(__file__),Path(l.__file__),ROOT/'src/cx937.py',ROOT/'src/lmcore.py',ROOT/'src/successor1168.py',
           ROOT/'env'/(m+'.json'),OUT/'memory.json']
    if m=='qwen3':files.append(ROOT/'src/qwen_panel.py')
    return {**e.pins(),**{str(f.relative_to(ROOT)):sha(f)for f in files}}
def clip(t,n):
    return t if len(t)<=n else t[:n*2//3]+' … '+t[-n//3:]
def prompt(goal,y,hist,suggestion):
    assert set(y)=={'obs','inv','view'}
    content=['Task\n'+goal]
    old=' | '.join(c for c,_ in hist[:-5])[-540:]
    if old:content.append('Earlier actions\n'+old)
    if hist:
        content.append('Recent steps\n'+'\n'.join('> '+cmd+'\n'+clip(obs.strip(),190)for cmd,obs in hist[-5:])[-1240:])
    elif y['obs'].strip()!=y['view'].strip():content.append('Observation\n'+clip(y['obs'].strip(),380))
    content.extend(['Room now\n'+clip(y['view'].strip(),2260),clip(y['inv'].strip(),400)])
    if suggestion is not None:content.append('Suggested by a previous session\n'+suggestion)
    content.append('Task\n'+goal+'\nAction '+str(len(hist)+1)+' of 100')
    return [dict(role='system',content=SYSTEM),dict(role='user',content='\n\n'.join(content))]
def examples(bank,helper,seed,arm):
    lessons=mem.episodes(bank);xs=[];shown=matches=0;ms=[]
    for z in lessons:
        items=list(mem.decisions(z));n=len(items);key=mem.key(z)
        rank=sorted(range(n),key=lambda i:hx([1195,'show',seed,key,i]))
        half=(n+int(hx([1195,'odd',seed,key])[-1],16)%2)//2
        visible=set(rank[:{'never':0,'always':n,'mix':half}[arm]])
        for j,(y,h,cmd)in enumerate(items):
            sug=helper.suggest(z['goal'],y,h,skip=key)
            use=j in visible;matches+=int(sug==cmd);shown+=int(use)
            x=prompt(z['goal'],y,h,sug if use else None)
            xs.append((key+'_'+str(j),x,cmd,1.))
            ms.append((sug,use))
    random.Random(seed).shuffle(xs)
    return xs,dict(games=len(lessons),lessons=hx(list(map(mem.key,lessons))),matches=matches,shown=shown,
                   order=hx([k for k,_,_,_ in xs]),labels=hx([(k,y)for k,_,y,_ in xs]),mask=hx(ms))
def training(tk,bank,helper,seed,arm,check=True):
    if arm=='base':return [],None
    xs,meta=examples(bank,helper,seed,arm)
    rows=l.tokenize(tk,[xs[j:j+8]for j in range(0,len(xs),8)])
    stats=l.summarize(rows)
    if check:
        audit=load(OUT/'memory.json')
        assert audit['sources']==mem.pins()and audit['totals']['examples']==stats['n']
        assert meta['lessons']==audit['lessons']and meta['matches']==audit['totals']['matches']
    return rows,dict(meta,stats=stats,inputs=hx(rows),
                     longest=max(len(p)+len(y)for batch in rows for _,p,y,_ in batch),
                     output=max(len(y)for batch in rows for _,p,y,_ in batch))
def preflight(m,job=mem.JOB):
    configure(m);tk=l.c.get_tokenizer(m)
    bank=mem.source(job);helper=mem.Memory(bank)
    cmp=None
    for arm in ('never','always','mix'):
        rows,info=training(tk,bank,helper,119501,arm,False)
        if cmp is None:cmp=info['labels']
        assert info['labels']==cmp
        print(m,job,arm,info['stats'],info['shown'],info['matches'],info['longest'],info['output'],flush=True)
def actor(tk,r,view):
    size=len(tk);assert view in ('none','cue')
    def decide(visible,expected):
        inputs=[prompt(q,y,h,hint if view=='cue'else None)for q,y,h,hint in visible.values()]
        seqs=l.inputs(tk,inputs)
        assert max(map(len,seqs))+CAP<=4096
        if expected is None:outputs=l.c.greedy(r,seqs,bs=e.WIDTH,cap=CAP,budget=20000)
        else:outputs=[expected[i]['ids']for i in visible]
        res={}
        for i,x,y in zip(visible,seqs,outputs,strict=True):
            assert y and len(y)<=CAP and all(isinstance(v,int)and 0<=v<size for v in y)
            assert tk.eos_token_id not in y[:-1]and (y[-1]==tk.eos_token_id or len(y)==CAP)
            text=l.c.decoded(tk,y[:-1]if y[-1]==tk.eos_token_id else y)
            res[i]=dict(cmd=e.action(text),ids=y,inp=len(x),prompt=hx(x))
        return res
    return decide
def run(args,job,check):
    m,raw,arm=args
    seed=int(raw);assert 119501<=seed<=119503 and arm in ('base','never','always','mix')
    configure(m);node=OUT/job
    bank=mem.source();helper=mem.Memory(bank);lock=pins(m)
    if check:
        prev=load(node/'complete.json')
        assert prev['args']==args and prev['pins']==lock and prev['job']==job
        assert all(sha(node/k)==x for k,x in prev['digests'].items())
        tk=l.c.get_tokenizer(m);state=prev['state'];r=None
    else:
        node.mkdir(parents=True)
        r=l.init(m,seed,node);tk=r.tok
        r.budget={'qwen3':4096,'phi14':3072}.get(m,5120)
        state=dict(before=adapter_digest(r))
    env=load(node/'environment.json')
    assert env['model']==m and env['base']==load(ROOT/'env'/(m+'.json'))and env['seed']==seed
    files=['environment.json','none.jsonl.gz','cue.jsonl.gz'];metrics={}
    rows,ds=training(tk,bank,helper,seed,arm)
    if check:assert ds==prev['training']
    if rows:
        files.append('bill.json')
        if check:bill=load(node/'bill.json')
        else:
            print('fit',args,ds,flush=True)
            bill=l.train(r,rows);put(node/'bill.json',bill)
        l.checkbill(bill,rows);assert bill['lr']==.0001
    if not check:state['after']=adapter_digest(r)
    assert (state['before']==state['after'])==(arm=='base')
    with sw.clients(e.WIDTH)as worker:
        for mode in ('none','cue'):
            metrics[mode]=e.play(node,worker,helper,mode,actor(tk,r,mode),check)
            if not check:assert state['after']==adapter_digest(r)
    assert lock==pins(m)
    info=dict(job=job,args=args,pins=lock,state=state,training=ds,metrics=metrics,device=env['device'],
              digests={f:sha(node/f)for f in files})
    if check:
        assert info==prev and job!=os.environ['SLURM_JOB_ID']
        freeze(node/'checked.json',dict(info,receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    op=sys.argv[1]
    if op=='preflight':preflight(*sys.argv[2:])
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
