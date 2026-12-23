"""Imitate whole-agent orders. Hold successful goals fixed while crossing history and view."""
import sqlite3,sys,os,random
from pathlib import Path
import shoplogs1191 as o
from shoplogs1191 import b,w,e,sh,hx,ROOT,sha,load
from buyer1171 import l,u,put
OUT=o.OUT
def pins(model,node):
    return {**e.pins(model),**o.pins(),**{str(f.relative_to(ROOT)):sha(f)for f in
          [Path(__file__),OUT/node/'checked.json',ROOT/'src/shop525.py']}}
def select(node,donor,arm,view,subset):
    x=o.read_folder(node,donor,arm,view)
    if subset=='all':return x
    assert subset=='common'
    y=o.read_folder(node,donor,'A'if arm=='I'else'I',view)
    x,_=o.common(x,y)
    return x
def schedule(row,subset):
    usable=[i for i,v in enumerate(row['legal'])if v]
    assert usable[0]==0 and usable[-1]==len(row['cmds'])-1
    if subset=='all':return usable
    assert subset=='common'
    return [usable[(2*k*(len(usable)-1)+9)//18]for k in range(10)]
def examples(node,donor,arm,view,subset,mode,seed):
    sessions=select(node,donor,arm,view,subset)
    stats=dict(games=len(sessions),offered=0,matches=0,shown=0,repeats=0)
    states=[];ids=[];show=[]
    for z in sessions:
        slots=schedule(z,subset)
        stats['repeats']+=len(slots)-len(set(slots))
        views=[b.observation(z['goal'],z['cmds'][:i],z['views'][:i+1])for i in slots]
        advertised=[j for j,obs in enumerate(views)if obs['suggestion']]
        ranks=sorted(advertised,key=lambda j:hx([1191,seed,z['id'],j]))
        count=(len(ranks)+int(hx([1191,'odd',seed,z['id']])[-1],16)%2)//2
        chosen=set(ranks[:count])if mode=='mix'else set(ranks)if mode=='cue'else set()
        for j,i in enumerate(slots):
            x=views[j]
            cmd=z['cmds'][i]
            assert z['legal'][i]
            if x['suggestion']:
                stats['offered']+=1
                stats['matches']+=int(w.click(x['suggestion'])==cmd.lower())
            show.append(j in chosen);stats['shown']+=int(j in chosen)
            ids.append((z['id']+'_'+str(j),cmd,i));states.append(x)
    return ids,states,show,stats
def dataset(tk,node,donor,arm,view,subset,mode,seed):
    ids,states,show,stats=examples(node,donor,arm,view,subset,mode,seed)
    texts,clips=b.prepare(tk,states,show)
    order=list(range(len(ids)));random.Random(seed).shuffle(order)
    steps=[[(ids[i][0],texts[i],ids[i][1],1.)for i in order[j:j+8]]for j in range(0,len(ids),8)]
    xs=l.tokenize(tk,steps)
    lens=[len(y)for batch in xs for _,_,y,_ in batch]
    assert max(lens)<=b.OUTPUT+1
    meta=dict(stats,labels=hx([ids[i]for i in order]),order=hx([ids[i][0]for i in order]),
              inputs=hx(xs),stats=l.summarize(xs),max_answer=max(lens),above_cap=sum(v>b.OUTPUT for v in lens),
              clipped=sum(v is not None for v in clips))
    return xs,meta
def target():
    ids=dict(list(w.goals('development').items())[384:768])
    assert len(ids)==384 and not set(ids).intersection(sh.split('development'))and not set(ids).intersection(sh.split('probe'))
    return ids
def configure(m):
    assert m in ('o37','qwen3','phi14')
    if m=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
    l.MODELS=tuple(set(l.MODELS+(m,)))
    b.parse=e.parse
def preflight(m,node,donor):
    configure(m)
    tk=l.c.get_tokenizer(m)
    order=None
    for arm in ('I','A'):
        labels=None
        for mode in ('none','cue','mix'):
            xs,d=dataset(tk,node,donor,arm,'cue','common',mode,119101)
            assert d['stats']['n']==10*d['games']
            if labels is None:labels=d['labels']
            if order is None:order=d['order']
            assert labels==d['labels']and order==d['order']
            print(m,donor,arm,mode,{k:d[k]for k in ('games','repeats','matches','offered','shown','max_answer','clipped')},flush=True)
    assert len(target())==384
def run(args,job,check):
    m,seed,node,donor,arm,view,subset,mode=args
    assert donor in ('o37','qwen3')and arm in ('I','A')and view in ('cue','none')and mode in ('cue','none','mix')
    seed=int(seed);assert seed in (119101,119102,119103)
    configure(m)
    goals=target();path=OUT/job;lock=pins(m,node)
    if check:
        prev=load(path/'complete.json')
        assert prev['args']==args and prev['job']==job and prev['pins']==lock
        assert all(sha(path/f)==d for f,d in prev['digests'].items())
        tk=l.c.get_tokenizer(m);r=None;state=prev['state']
    else:
        path.mkdir(parents=True)
        r=l.init(m,seed,path);tk=r.tok
        r.budget={'qwen3':4096,'phi14':2688}.get(m,5120)
        state={'before':u.adapter_digest(r)}
    meta=load(path/'environment.json')
    assert meta['model']==m and meta['seed']==seed and meta['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=dataset(tk,node,donor,arm,view,subset,mode,seed)
    if check:
        assert prev['training']==ds
        bill=load(path/'bill.json')
    else:
        print('training',args,ds,flush=True);bill=l.train(r,xs);put(path/'bill.json',bill)
        state['after']=u.adapter_digest(r)
    l.checkbill(bill,xs)
    assert state['after']!=state['before']and bill['lr']==.0001
    files=['environment.json','none.jsonl.gz','cue.jsonl.gz','bill.json']
    scores={}
    with w.shop()as env:
        for v in ('none','cue'):
            scores[v]=b.evaluate(path,env,goals,v,r,tk)
            if not check:assert state['after']==u.adapter_digest(r)
    assert env.summary['n']==2*len(goals)and env.summary.get('settled',0)==sum(v['checkout']for v in scores.values())
    assert env.summary['actions']==sum(v['actions']for v in scores.values())
    assert pins(m,node)==lock
    rec=dict(args=args,job=job,state=state,training=ds,metrics=scores,pins=lock,device=meta['device'],
             summary=env.summary,digests={k:sha(path/k)for k in files})
    if check:
        assert rec==prev and job!=os.environ['SLURM_JOB_ID']
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
if __name__=='__main__':
    op=sys.argv[1]
    if op=='preflight':preflight(*sys.argv[2:])
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
