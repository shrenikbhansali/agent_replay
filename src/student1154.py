"""Fit agents on verified ALFWorld collections, run interactive tasks and replay them on CPU."""
import sqlite3,os,sys,json,time,statistics,random,functools
import teacher1153 as a
from teacher1153 import h,hx,sha,ROOT,Path,put
OUT=ROOT/'results/program/1154'
LOCK=a.OUT/'checked.json'
CAP=20
MODELS=('o37','gr8','phi14','ms24','o332','llama31','gemma3','qwen3')
def config(args):
    m,seed,arm,support,n=args
    assert m in MODELS and arm in ('base','hash','human','memory','visible','hashall','memoryall')
    assert support in ('none','cue')and 0<int(n)<=120
    return m,int(seed),arm,support,int(n)
def pins(m,arm):
    base=[Path(__file__).resolve(),ROOT/'notes/1154_pre.md',ROOT/'env'/(m+'.json'),
          ROOT/'src/cxlearn938.py',ROOT/'src/cx937.py',ROOT/'src/lmcore.py']
    if arm!='base':base.append(LOCK)
    return dict(a.pins(),**{str(p.relative_to(ROOT)):sha(p)for p in base})
@functools.lru_cache(None)
def table():return a.prior()
def cue(intro,hist):
    info=h.extract(intro)
    item=info['target']
    if not item:return 'No suggestion.'
    if info['flag']=='light'and any(c.startswith('take '+item+' ') and 'Nothing happens'not in s for c,s in hist):
        item=info['destination']
    tried={cmd[6:] for cmd,obs in hist if cmd.startswith('go to ') and 'You arrive at 'in obs}
    options=[p for p in info['places']if p not in tried]
    if not options:return 'No suggestion.'
    place=a.select('memory',dict(goal=info['goal'],item=item,options=options),table())
    return 'If still looking for '+item+', try '+place+'.'
def render(intro,hist,menu,support,keep=50):
    system=('Play ALFWorld. Complete the household task. Use the observations to track what you have seen and carried. '
            'Search unexplored places if needed. Respond with exactly one available command, with no explanation.')
    body=intro.strip()+'\n'
    if hist:body+='\n'.join('> '+c+'\n'+s.strip() for c,s in hist[-keep:])+'\n'
    if support=='cue':body+='Memory suggestion: '+cue(intro,hist)+'\n'
    body+='Task: '+h.mission(intro)+'\nAvailable commands:\n'+'\n'.join(menu)+'\nNext command:'
    return [dict(role='system',content=system),dict(role='user',content=body)]
def prompts(tk,items,support):
    import cxlearn938 as l
    msgs=[render(*x,support) for x in items]
    ids=l.inputs(tk,msgs)
    for i,y in enumerate(ids):
        if len(y)<=4000:continue
        for keep in (32,24,16,8,4,2,1):
            msgs[i]=render(*items[i],support,keep=keep)
            ids[i]=l.inputs(tk,[msgs[i]])[0]
            if len(ids[i])<=4000:break
        assert len(ids[i])<=4000
    return msgs,ids
def dataset(tk,seed,arm):
    import cxlearn938 as l
    if arm=='base':return [],None
    proof=json.loads(LOCK.read_text())
    assert proof['pins']==a.pins()
    mode='memory' if arm=='visible'else arm.removesuffix('all')
    rows=a.read(mode,proof['jobs'][mode])
    assert sha(a.OUT/mode/proof['jobs'][mode]/'trace.jsonl')==proof['traces'][mode]
    use=proof['common'] if not arm.endswith('all') else [j for j,g in enumerate(rows)if g['win']]
    items=[];targets=[];dropped=0
    for j in use:
        g=rows[j];ss=g['steps'];assert g['win']
        valid=[i for i,s in enumerate(ss) if s['cmd'] in s['menu']]
        assert valid
        dropped+=len(ss)-len(valid)
        for p in range(8):
            i=valid[(2*p+1)*len(valid)//16]
            hist=[(x['cmd'],y['obs'])for x,y in zip(ss[:i],ss[1:i+1])]
            items.append((ss[0]['obs'],hist,ss[i]['menu']))
            targets.append((g['key']+'_'+str(p),ss[i]['cmd'],i))
    msgs,_=prompts(tk,items,'cue'if arm=='visible'else'none')
    order=list(range(len(items))); random.Random(seed).shuffle(order)
    steps=[[(targets[i][0],msgs[i],targets[i][1],1.)for i in order[j:j+8]]for j in range(0,len(order),8)]
    enc=l.tokenize(tk,steps)
    return enc,dict(games=len(use),excluded=dropped,labels=hx([targets[i]for i in order]),inputs=hx(enc),stats=l.summarize(enc))
def action(tk,ids):
    import cx937 as c
    assert 0<len(ids)<=CAP and (ids[-1]==tk.eos_token_id or len(ids)==CAP) and tk.eos_token_id not in ids[:-1]
    y=c.decoded(tk,ids[:-1] if ids[-1]==tk.eos_token_id else ids).strip()
    return y.splitlines()[0].strip() if y else 'invalid'
def batch(env,keys,tk,support,r=None,expected=None):
    import cxlearn938 as l
    s=env.reset(keys);initial={i:y[0]for i,y in s.items()}
    hist={i:[]for i in s};traces=[[]for _ in keys]
    for turn in range(50):
        active=[i for i in s if not s[i][-1]]
        if not active:break
        _,xs=prompts(tk,[(initial[i],hist[i],s[i][1])for i in active],support)
        if r is None:ys=[expected[i]['steps'][turn]['ids']for i in active]
        else:ys=l.generate(r,xs,cap=CAP)
        acts={i:action(tk,z)for i,z in zip(active,ys,strict=True)}
        nxt=env.step(acts)
        for i,x,z in zip(active,xs,ys,strict=True):
            c=acts[i];hist[i].append((c,nxt[i][0]))
            traces[i].append(dict(prompt=hx(x),tokens=len(x),before=hx(s[i]),ids=z,cmd=c,legal=c in s[i][1],after=hx(nxt[i])))
            s[i]=nxt[i]
    return [dict(key=hx(k),family=h.parts(k)[0],room=h.parts(k)[1],win=bool(s[i][-1]),steps=traces[i])for i,k in enumerate(keys)]
def metrics(rows):
    return dict(n=len(rows),wins={str(t):sum(g['win']and len(g['steps'])<=t for g in rows)for t in (10,15,30,50)},
        cost=statistics.mean(len(g['steps']) if g['win']else 50 for g in rows),
        illegal=sum(not s['legal']for g in rows for s in g['steps']),
        actions=sum(len(g['steps'])for g in rows),inp=sum(s['tokens']for g in rows for s in g['steps']),
        out=sum(len(s['ids'])for g in rows for s in g['steps']))
def run(args,job,check):
    import cxlearn938 as l
    start=time.monotonic();m,seed,arm,support,n=config(args);path=OUT/job
    keys=h.panels()['probe'][:n]
    if not check:
        path.mkdir(parents=True)
        l.MODELS=tuple(set(l.MODELS+MODELS))
        r=l.init(m,seed,path);tk=r.tok
        if m=='ms24':r.budget=4096
    else:
        r=None;tk=l.c.get_tokenizer(m)
        prev=json.loads((path/'complete.json').read_text())
        assert prev['args']==args and prev['job']==job and prev['pins']==pins(m,arm)
        assert all(sha(path/k)==v for k,v in prev['digests'].items())
    rows,ds=dataset(tk,seed,arm)
    files=['environment.json','trace.jsonl']
    if rows:
        files.extend(['bill.json','adapter.safetensors'])
        if not check:
            from peft import get_peft_model_state_dict
            from safetensors.torch import save_file
            print('training',ds,flush=True)
            bill=l.train(r,rows);put(path/'bill.json',bill)
            save_file({k:v.detach().cpu().contiguous()for k,v in get_peft_model_state_dict(r.net).items()},str(path/'adapter.safetensors'))
        else:bill=json.loads((path/'bill.json').read_text())
        l.checkbill(bill,rows)
        print('trained',bill['loss'][:2],bill['loss'][-2:],round(time.monotonic()-start,1))
    if check:
        assert ds==prev['training']
        expected=[json.loads(x)for x in(path/'trace.jsonl').read_text().splitlines()]
        assert len(expected)==n
    results=[]
    with h.pool(3,keys)as env,(path/'trace.jsonl').open('r'if check else 'x')as f:
        for j in range(0,n,40):
            subset=keys[j:j+40]
            batchrows=batch(env,subset,tk,support,r,expected[j:j+40]if check else None)
            if check:assert batchrows==expected[j:j+40]
            else:
                for g in batchrows:print(json.dumps(g,separators=(',',':')),file=f)
                f.flush()
            results.extend(batchrows)
            print('checked'if check else 'live',job,args,metrics(results),round(time.monotonic()-start,1),flush=True)
    rec=dict(job=job,args=args,pins=pins(m,arm),training=ds,metrics=metrics(results),digests={k:sha(path/k)for k in files})
    if check:
        assert prev==rec
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
if __name__=='__main__':
    if sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:
        assert sys.argv[1]=='run'
        run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
