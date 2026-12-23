"""Act on every page in WebShop, with a public listing recommender and inspection memory."""
import sqlite3,os,sys,json,random,re,collections,gzip,statistics,time
import orders1170 as o
from orders1170 import w,p,sh,ROOT,Path,read,hx,put,sha
import cxlearn938 as l
import successor1168 as u
OUT=ROOT/'results/program/1171'
PLAN=ROOT/'notes/1171_pre.md'
TEACHER='7924617'
CAP=15
OUTPUT=96
SYSTEM=('You are shopping in WebShop. Find the product that best meets the request, compare variants, '
        'select requested options on the product page, and click buy now. Use at most 15 actions. '
        'Write one action only. Issue search[keywords] to search or click[label] with an available label to click. '
        'On an item page click[< prev] goes back to the results. End with click[buy now].')
def pins(m):
    paths=[Path(__file__).resolve(),Path(o.__file__),Path(u.__file__),PLAN,o.OUT/TEACHER/'checked.json',
           ROOT/'env'/(m+'.json'),ROOT/'src/cxlearn938.py',ROOT/'src/cx937.py',ROOT/'src/lmcore.py']
    if m=='qwen3':paths.append(ROOT/'src/qwen_panel.py')
    return {**o.pins(),**{str(f.relative_to(ROOT)):sha(f)for f in paths}}
def listings(view):
    text,menu=view[:2];labels=menu['clickables']
    if 'buy now'in labels or not any(re.fullmatch('[a-z0-9]{10}',v)for v in labels):return []
    if len([v for v in labels if v not in w.NAV])>10:return []
    return w.products(text,menu)
def suggestion(goal,items,seen):
    if not items:return None
    ev=w.event(goal,'open',items)
    pool=sorted(range(len(items)),key=lambda i:-ev['lex'][i])[:3]
    for i in pool:
        if items[i]['key']not in seen:return items[i]['key']
    k=w.found(ev,[(i,seen[items[i]['key']])for i in pool])
    return items[k]['key']
def observation(goal,cmds,seq):
    assert len(seq)==len(cmds)+1
    seen={}
    for before,cmd,after in zip(seq[:-1],cmds,seq[1:],strict=True):
        if cmd.startswith('click[') and 'buy now'in after[1]['clickables']:
            key=cmd[6:-1]
            if key in [v['key'] for v in listings(before)]:
                seen[key]=w.option_sets(*after[:2])[0]
    obs,menu=seq[-1][:2];items=listings(seq[-1])
    advice=suggestion(goal,items,seen)
    memory=[]
    for key,groups in seen.items():
        desc=' ; '.join(g['name']+' = '+' | '.join(g['values'])for g in groups)
        memory.append(key+'  '+(desc or 'no listed variants'))
    return dict(goal=goal,actions='\n'.join(cmds),memory='\n'.join(memory),
                page=obs,labels=' | '.join(menu['clickables']),bar=menu['has_search_bar'],
                suggestion=advice,left=CAP-len(cmds))
def present(x,assist,bound=None):
    def narrow(v,n):
        if not bound or len(v)<=n*bound:return v
        w0=n*bound//2
        return v[:w0]+' … '+v[-w0:]
    parts=['Request\n'+x['goal']]
    if x['actions']:parts.append('Actions taken\n'+narrow(x['actions'],2))
    if x['memory']:parts.append('Inspected items and options\n'+narrow(x['memory'],4))
    parts.append('Current page\n'+narrow(x['page'],7))
    if x['bar']:parts.append('Search is available.')
    if x['labels']:parts.append('Clickable labels\n'+narrow(x['labels'],4))
    if assist and x['suggestion']:parts.append('The listing helper recommends '+x['suggestion']+'.')
    parts.append('Actions left '+str(x['left'])+'. Next action')
    return [dict(role='system',content=SYSTEM),dict(role='user',content='\n\n'.join(parts))]
def prepare(tk,states,modes):
    # Use the same clipping rule in both arms, based on the longer presentation.
    both=[present(x,True)for x in states]
    ids=l.inputs(tk,both)
    msg=[];shortened=[]
    for x,mode,v in zip(states,modes,ids,strict=True):
        bound=None
        if len(v)>3970:
            for bound in (640,400,240,128,64):
                if len(l.inputs(tk,[present(x,True,bound)])[0])<=3970:break
            else:raise ValueError('prompt exceeds context')
        msg.append(present(x,mode,bound));shortened.append(bound)
    return msg,shortened
def dataset(tk,arm,seed):
    if arm=='base':return [],None
    assert arm in ('independent','advised','half','early','late')
    rows=o.get(TEACHER)
    examples=[];st=[];modes=[]
    counts=collections.Counter()
    for z in rows:
        marked=0
        selected=set(sorted(range(4),key=lambda j:hx([1171,seed,z['id'],j]))[:2])
        for i,c in enumerate(z['cmds']):
            x=observation(z['goal'],z['cmds'][:i],z['views'][:i+1])
            use=False
            if x['suggestion']:
                counts['offered']+=1
                counts['matches']+=int(w.click(x['suggestion'])==c)
                use=(arm=='advised'or (arm=='half'and marked in selected)or
                     (arm=='early'and marked<2)or(arm=='late'and marked>=2))
                marked+=1
            counts['shown']+=int(use);st.append(x);modes.append(use)
            examples.append((z['id']+'_'+str(i),c))
        assert marked==4,(z['id'],marked)
    texts,limits=prepare(tk,st,modes)
    order=list(range(len(st)));random.Random(seed).shuffle(order)
    batches=[[(examples[i][0],texts[i],examples[i][1],1.)for i in order[j:j+8]]for j in range(0,len(st),8)]
    train=l.tokenize(tk,batches)
    lengths=[len(a)for step in train for k,q,a,_ in step]
    return train,dict(games=len(rows),labels=hx([examples[i]for i in order]),inputs=hx(train),stats=l.summarize(train),
                     clipped=sum(v is not None for v in limits),max_answer=max(lengths),
                     above_cap=sum(v>OUTPUT for v in lengths),**counts)

def parse(tk,y,menu):
    assert 0<len(y)<=OUTPUT and tk.eos_token_id not in y[:-1]
    stop=y[-1]==tk.eos_token_id
    assert stop or len(y)==OUTPUT
    z=l.c.decoded(tk,y[:-1]if stop else y).strip()
    c=z.splitlines()[0].strip() if z else ''
    match=re.fullmatch(r'(search|click)\[(.+)\]',c)
    if not match or len(c)>=2048:return 'invalid[]',False
    op,val=match.groups()
    if op=='search':
        if not val.strip()or val.strip().startswith('<')or '\0'in val:return 'invalid[]',False
        return c,True
    # The published simulator normalizes click arguments to lowercase.
    return c,val.lower()in menu['clickables']and val.lower()!='search'
def play(env,goals,view,tk,r,prev=None):
    init=env.start(list(goals));seq=[[v]for v in init]
    cmds=[[]for _ in goals];traces=[[]for _ in goals];qs=list(goals.values())
    for j in range(CAP):
        active=[i for i in range(len(init))if not seq[i][-1][-1]]
        if not active:break
        states=[observation(qs[i],cmds[i],seq[i])for i in active]
        prompts,limits=prepare(tk,states,[view=='cue']*len(active))
        xs=l.inputs(tk,prompts)
        assert max(map(len,xs))+OUTPUT<=4096
        if r is None:ys=[prev[i]['steps'][j]['ids']for i in active]
        else:ys=l.generate(r,xs,cap=OUTPUT)
        actions={i:parse(tk,y,seq[i][-1][1])for i,y in zip(active,ys,strict=True)}
        nxt=env.step({i:z[0]for i,z in actions.items()})
        for i,x,y,v,limit in zip(active,xs,ys,states,limits,strict=True):
            c,legal=actions[i];a=v['suggestion']
            traces[i].append(dict(ids=y,prompt=hx(x),tokens=len(x),before=hx(seq[i][-1]),after=hx(nxt[i]),
                                  cmd=c,legal=legal,suggested=bool(a),agrees=bool(a and c.lower()==w.click(a)),limit=limit))
            cmds[i].append(c);seq[i].append(nxt[i])
    return [dict(key=hx(k),reward=seq[i][-1][2],settled=seq[i][-1][-1],steps=traces[i])for i,k in enumerate(goals)]
def metrics(rows):
    allsteps=[s for z in rows for s in z['steps']]
    return dict(n=len(rows),success=sum(z['reward']==1 for z in rows),reward=statistics.mean(z['reward']for z in rows),
        checkout=sum(z['settled']for z in rows),actions=len(allsteps),invalid=sum(not v['legal']for v in allsteps),
        offered=sum(v['suggested']for v in allsteps),agrees=sum(v['agrees']for v in allsteps),
        clipped=sum(v['limit']is not None for v in allsteps),tokens_in=sum(v['tokens']for v in allsteps),
        tokens_out=sum(len(v['ids'])for v in allsteps),returns=sum(v['cmd'].lower()=='click[< prev]'for v in allsteps),
        queries=sum(v['cmd'].startswith('search[')for v in allsteps))
def readrows(dest):
    with gzip.open(dest,'rt')as f:return [json.loads(row)for row in f]
def evaluate(path,env,goals,support,r,tk):
    dest=path/(support+'.jsonl.gz');check=r is None
    if check:
        expected=readrows(dest);assert len(expected)==len(goals)
    results=[]
    with gzip.open(dest,'rt'if check else'xt',compresslevel=3)as f:
        for i in range(0,len(goals),48):
            subset=dict(list(goals.items())[i:i+48])
            rows=play(env,subset,support,tk,r,expected[i:i+48]if check else None)
            if check:assert rows==expected[i:i+48]
            else:
                for z in rows:print(json.dumps(z,separators=(',',':')),file=f)
                f.flush()
            results+=rows
            print('checked'if check else'live',support,metrics(results),flush=True)
    assert list(map(hx,goals))==[z['key']for z in results]
    return metrics(results)

def run(args,job,check):
    model,arm,seed,block,n=args
    assert model in ('qwen3','o37','phi14','gr8','ms24')and block in ('probe','extra')
    if model=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
    goals=sh.split('probe')if block=='probe'else dict(list(w.goals('development').items())[384:])
    goals=dict(list(goals.items())[:int(n)])
    assert len(goals)==int(n)>0
    path=OUT/job;lock=pins(model);seed=int(seed)
    if check:
        prev=read(path/'complete.json')
        assert prev['pins']==lock and prev['args']==args and prev['job']==job
        assert all(sha(path/f)==k for f,k in prev['digests'].items())
        r=None;tk=l.c.get_tokenizer(model);state=prev['state']
    else:
        path.mkdir(parents=True)
        l.MODELS=tuple(set(l.MODELS+(model,)))
        r=l.init(model,seed,path);tk=r.tok
        r.budget={'qwen3':4096,'phi14':2688,'ms24':2304}.get(model,5120)
        state={'before':u.adapter_digest(r)}
    meta=read(path/'environment.json')
    assert meta['model']==model and meta['base']==read(ROOT/'env'/(model+'.json'))and meta['seed']==seed
    train,ds=dataset(tk,arm,seed)
    files=['environment.json','none.jsonl.gz','cue.jsonl.gz']
    if train:
        files.append('bill.json')
        if check:bill=read(path/'bill.json')
        else:
            print('training',args,ds,flush=True)
            bill=l.train(r,train);put(path/'bill.json',bill)
        l.checkbill(bill,train)
        assert bill['lr']==1e-4
    if check:assert ds==prev['training']
    else:state['after']=u.adapter_digest(r)
    assert (state['before']==state['after'])==(not train)
    with w.shop()as env:
        scores={}
        for name in ('none','cue'):
            scores[name]=evaluate(path,env,goals,name,r,tk)
            if not check:assert state['after']==u.adapter_digest(r)
    assert env.summary['n']==2*len(goals)
    assert env.summary['settled']==sum(v['checkout']for v in scores.values())
    assert env.summary['actions']==sum(v['actions']for v in scores.values())
    assert pins(model)==lock
    rec=dict(job=job,args=args,pins=lock,training=ds,state=state,metrics=scores,device=meta['device'],
             summary=env.summary,digests={k:sha(path/k)for k in files})
    if check:
        assert rec==prev and job!=os.environ['SLURM_JOB_ID']
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
def preflight(m):
    if m=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
    tk=l.c.get_tokenizer(m)
    for a in ('independent','advised'):
        rows,ds=dataset(tk,a,117101)
        print(m,a,ds,flush=True)
        assert ds['matches']==ds['offered']==1296
        if a=='independent':first=ds
        else:assert first['labels']==ds['labels'] and first['stats']['out']==ds['stats']['out']
if __name__=='__main__':
    op=sys.argv[1]
    if op=='preflight':preflight(sys.argv[2])
    else:
        assert op in ('run','check')
        run(sys.argv[3:]if op=='check'else sys.argv[2:],sys.argv[2]if op=='check'else os.environ['SLURM_JOB_ID'],op=='check')
