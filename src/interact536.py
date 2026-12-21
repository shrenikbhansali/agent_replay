"""Shared training-source games for readers, executable decisions and the original demonstrators."""
import sqlite3,contextlib,collections,csv,functools,math
from practice535 import (ROOT,Path,sha,hx,load,put,json,os,sys,time,NS,BUDGET,NAMES,ARMS,
    compiler,actor,open527,question,archive,tokenizer)
import practice535 as training,grid507 as grid,procedure519 as home,shop525 as shop
from clause532 import first
from generate526 import greedy,decoded,check,prepare
from skill510 import Verbal
OUT=ROOT/'results/program/536'
PLAN=ROOT/'notes/536_pre.md'
LIMIT=dict(home=50,grid=12,shop=15)
BATCH=dict(home=24,grid=112,shop=48)
def files(m):
    return [Path(__file__),PLAN,ROOT/'src/clause532.py',*training.files(m if m in NAMES else 'olmo7')]
def pins(d,m):
    base={str(k.relative_to(ROOT)):sha(k)for k in files(m)}
    family={'home':home.hashes,'grid':grid.commitments,'shop':shop.proofs}[d]()
    return dict(core=base,env=family)
def options(d,m,v,draw,trained,modes):
    assert d in BUDGET and modes and len(set(modes))==len(modes)
    if m=='fixed':
        assert v=='N'and draw==trained=='0'and modes==('TXPH'if d=='shop'else'TPH')
    else:
        assert m in NAMES and v in (*ARMS,'F')and set(modes)<=set('PMHB')and int(draw)>=1
        assert str(trained).isdigit() and (trained=='0')==(v=='F')
    return NS(domain=d,m=m,v=v,draw=draw,trained=trained,modes=modes,seed=10534+int(draw))
def tag(a):return '_'.join(['agent536',a.domain,a.m,a.v,a.draw,a.modes])
def dest(a):return OUT/a.domain/a.m/(a.v+a.draw)/a.modes
def root(a,job):
    return ROOT/'runs'/(tag(a)+'_'+job)
def state(obs,menu,score,end,info=None):
    assert isinstance(obs,str)and 0<=score<=1
    return dict(obs=obs,menu=menu,score=float(score),end=bool(end),info=info)
def household(x):
    obs,menu,end=x
    return state(obs,menu,int(end),end)
def gridstate(g,info=None):
    if g.env.done:return state('',[],g.env.score,True,info)
    st,_=g.observe('F')
    return state(st['obs'],st['menu'],g.env.score,False,info)
def steps_grid(g,x,cmd):
    obs=x['obs'];menu=x['menu']
    st,_=g.observe('F')
    assert st['obs']==obs and st['menu']==menu
    if cmd in menu and menu.index(cmd)in st['allowed']:
        g.move(st,menu.index(cmd),None)
        info=g.logs[-1]['info']
    else:
        g.cmds.append(cmd);g.seen.add((obs,cmd))
        info=dict(actions=[],planned=0,invalid=1)
        g.logs.append(dict(state=st,action=cmd,info=info))
    return gridstate(g,info)
class Session:
    def __init__(self,d,w,goals):
        self.d=d;self.w=w;self.goals=goals
    def start(self,keys):
        d=self.d
        if d=='grid':
            self.playing=[grid.Game(t,s,*self.w)for t,s in keys]
            return [(g.env.goal,gridstate(g))for g in self.playing]
        if d=='home':return [(home.mission(x[0]),household(x))for x in self.w.reset(keys).values()]
        return [(self.goals[k],state(*x))for k,x in zip(keys,self.w.start(keys))]
    def step(self,xs,cmds):
        if self.d=='grid':
            return {i:steps_grid(self.playing[i],xs[i],c)for i,c in cmds.items()}
        return {i:household(y)if self.d=='home'else state(*y)for i,y in self.w.step(cmds).items()}
    def finish(self):
        if self.d=='grid':
            for g in self.playing:g.env.close()
@contextlib.contextmanager
def environment(d):
    if d=='grid':
        with grid.world()as stack:
            keys=[(t,s)for s in range(12300,12312)for t in stack[0]['seeds']]
            assert len(keys)==336
            yield Session(d,stack,None),keys
    elif d=='home':
        keys=home.panels()['probe'];assert len(keys)==120
        with home.pool(3,keys)as w:yield Session(d,w,None),keys
    else:
        assert d=='shop'
        targets=shop.goals('probe');assert len(targets)==384
        with shop.shop()as w:yield Session(d,w,targets),list(targets)
def plain(x):return x['obs'],x['menu'],x['end']
def web(x):return [x['obs'],x['menu'],x['score'],x['end']]
class Tutor:
    def __init__(self,d,q,x,mode):
        assert mode in 'TX'
        self.d=d;self.obj=None
        if d=='shop':self.obj=shop.Trial(q,web(x),'LL'if mode=='T'else'XL')
        if d=='home':self.obj=home.Attempt(plain(x),'human')
    def stopped(self):
        return bool(self.obj is not None and self.obj.stop)
    def command(self,q,x,past):
        u=self.obj
        if self.d=='grid':
            from bind515 import bind
            menu=x['menu'];obs=x['obs']
            allowed=grid.control(menu,obs,{(v['obs'],v['cmd'])for v in past},'F')
            st=dict(obs=obs,menu=menu,allowed=allowed)
            j,_=bind(q,st,[v['cmd']for v in past],[v['obs']for v in past])
            return menu[j]
        if self.d=='home':
            data=dict(action=home.choose('human',u.event),digest=hx(u.event))if u.needs()else None
            return u.command(data)
        if u.next['kind']=='select':u.advance(shop.deterministic(u.next['content'],'L'))
        assert u.next['kind']=='command'
        return u.next['text']
    def update(self,c,y):
        if self.d=='home':self.obj.update(c,plain(y))
        if self.d=='shop':self.obj.step(web(y))
def legal(d,q,x,past,c):
    opts=x['menu']
    if d=='shop':
        if c.startswith('search['):return bool(opts['has_search_bar']and c[7:-1]and c.endswith(']'))
        return c.startswith('click[')and c.endswith(']')and c[6:-1]in opts['clickables']and c!='click[search]'
    return c in compiler.menus(d,q,x['obs'],opts,past)
def literal(d,x,text):
    if d=='shop':
        cmd,kind=open527.issue(text,x['menu'])
        return cmd if len(cmd)<2048 else 'invalid 527'
    return first(text)
def limit(d,x):
    if d=='home':return 24
    if d=='grid':return 16
    return 48 if x['menu']['has_search_bar']else 32
def describe(d,q,x,past):
    # Any unsupported page with too many off-page buttons is left to the reader.
    if d=='shop':
        y=x['menu'];tags=y['clickables']
        if not y['has_search_bar']and 'buy now'not in tags and len([c for c in tags if c not in shop.NAV])>10:
            return set(),{},[]
    return compiler.describe(d,q,x['obs'],x['menu'],past)
def fallback(d,q,x,past,desc):
    actions=desc[2]
    if not actions:return 'invalid 527'
    key=hx(['536',q,x['obs'],[h['cmd']for h in past]])
    return min(actions,key=lambda c:hx([key,c]))
class Memory:
    def __init__(self,bank):
        self.rank=Verbal([dict(goal=g['goal'],steps=[dict(state=dict(obs=r['obs']),action=r['cmd'])for r in g['steps']])for g in bank])
    @functools.lru_cache(maxsize=2048)
    def best(self,q,start):
        ids=self.rank.retrieve(q,start)
        return tuple((i,self.rank.index[i][-1][:900])for i in ids)
    def query(self,tr,q,start,body):
        pairs=self.best(q,start)
        for count in (2,1):
            msg=('Historical examples from other games. The objects, numbers and options here may differ. '
                'Follow the current request and view, not the old ones.\n'+'\n'.join(s for i,s in pairs[:count])+
                '\n\nCurrent game\n'+body)
            if len(prepare(tr,msg))<=3800:return msg,[i for i,s in pairs[:count]]
        return body,[]
def ask(tr,d,q,x,past,mem):
    body=question(tr,d,q,x['obs'],x['menu'],past)
    if mem is None:return body,[]
    return mem.query(tr,q,(past[0]if past else x)['obs'],body)
def modelcall(reader):
    def call(req,t):
        rec={}
        for cap in sorted(set(r[1]for r in req.values())):
            qs={i:r[0]for i,r in req.items()if r[1]==cap}
            rec.update(greedy(reader,qs,cap=cap,budget=22528))
        return {i:(v,decoded(reader.tok,v))for i,v in rec.items()}
    return call
def batch(env,keys,mode,program,mem,tr,call,collect=None):
    d=env.d;init=env.start(keys)
    qs={i:q for i,(q,_)in enumerate(init)}
    xs={i:x for i,(_,x)in enumerate(init)}
    assert len(qs)==len(keys)and all(not x['end']for x in xs.values())
    paths=[[]for _ in keys];past=[[]for _ in keys]
    tut=[Tutor(d,q,x,mode)for q,x in init]if mode in 'TX'else []
    for t in range(LIMIT[d]):
        recs={};cmds={};req={}
        for i,x in xs.items():
            if x['end']or tut and tut[i].stopped():continue
            q=qs[i];p=past[i];assert len(p)==t
            note=dict(before=hx(x),rule=None,examples=[],reader=None)
            recs[i]=note
            if tut:
                cmds[i]=tut[i].command(q,x,p);continue
            desc=describe(d,q,x,p)if mode in 'HB'or call is None else None
            hit=compiler.propose(program,desc)if mode in 'HB'else None
            if hit is not None:
                note['rule']=hit['index'];cmds[i]=hit['action'];continue
            if call is None:
                cmds[i]=fallback(d,q,x,p,desc);continue
            text,ids=ask(tr,d,q,x,p,mem if mode in 'MB'else None)
            req[i]=text,limit(d,x)
            note['examples']=ids
        if req:
            generated=call(req,t);assert set(generated)==set(req)
            for i in req:
                out,s=generated[i];cmds[i]=literal(d,xs[i],s)
                recs[i]['reader']=out
        if not cmds:break
        cmds={i:cmds[i]for i in sorted(cmds)}
        ys=env.step(xs,cmds);assert set(ys)==set(cmds)
        for i,c in cmds.items():
            x=xs[i];q=qs[i];p=past[i];y=ys[i]
            if tut:tut[i].update(c,y)
            ok=legal(d,q,x,p,c)
            if recs[i]['rule']is not None:assert ok
            if d=='shop':assert y['score']==0 or y['end']and c=='click[buy now]'
            recs[i].update(cmd=c,legal=int(ok),same=int(x['obs']==y['obs']and x['menu']==y['menu']),
                 after=hx(y),native=len(y['info']['actions'])if d=='grid'else 1)
            if collect is not None:collect(i,q,p,x,c,y,recs[i])
            p.append(dict(obs=x['obs'],menu=x['menu'],cmd=c));paths[i].append(recs[i]);xs[i]=y
    env.finish()
    out=[]
    for i,k in enumerate(keys):
        q=qs[i];y=xs[i];history=paths[i]
        assert 0<=len(history)<=LIMIT[d]
        assert y['end']or len(history)==LIMIT[d]or tut and tut[i].stopped()
        success=int(y['score']==1 if d=='shop'else y['score']>0)
        out.append(dict(case=hx(k),mission=hx(q),first=hx(init[i][1]),path=history,score=y['score'],end=y['end'],win=success))
    return out

def slices(keys,d):
    n=BATCH[d]
    for j in range(0,len(keys),n):yield j,keys[j:j+n]
def weights(a,tr=None):
    if a.m=='fixed'or a.v=='F':return None,None
    params=training.opts(a.m,a.v,a.draw)
    d=training.receipt(params,a.trained,tr)
    return d/'adapter.safetensors',sha(d/'complete.json')
def run(*args):
    os.umask(0o077)
    a=options(*args);domain=a.domain;start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    bank,doc=archive(domain);memos=Memory(bank);proof=pins(domain,a.m)
    weights_file,origin=weights(a)
    if a.m=='fixed':
        path=root(a,job);path.mkdir(exist_ok=False,parents=True)
        put(path/'args.json',vars(a));tr=None;call=None
    else:
        import torch
        from lmcore import make_run
        from schoollm import loadweights
        torch.set_num_threads(1);torch.backends.cuda.enable_cudnn_sdp(False)
        path=make_run(tag(a),a,files(a.m));r=actor(a.m,path,a.seed,.0001)
        tr=r.tok
        if weights_file:loadweights(r,weights_file)
        r.net.eval()
        call=modelcall(r)
    count=0;records=0;first={};calls=0
    with environment(domain)as (env,keys),(path/'rollouts.jsonl').open('x')as f:
        order=hx(keys);assert len(set(keys))==len(keys)and not set(map(hx,keys))&set(g['case']for g in bank)
        for mode in a.modes:
            for j,block in slices(keys,domain):
                results=batch(env,block,mode,doc['program'],memos,tr,call)
                for k,x in zip(block,results):
                    assert x['case']==hx(k)
                    sig=hx([x['mission'],x['first']]);assert first.setdefault(k,sig)==sig
                    records+=1;count+=len(x['path']);calls+=sum(y['reader']is not None for y in x['path'])
                    print(json.dumps([mode,x],allow_nan=False,separators=(',',':')),file=f)
                f.flush()
                print('played',j,mode,len(block),records,count,calls,round(time.monotonic()-start,2),flush=True)
    if domain=='shop':assert env.w.summary['n']==records and env.w.summary['actions']==count
    assert records==len(keys)*len(a.modes)and len(first)==len(keys)
    print('done',put(path/'complete.json',dict(pins=proof,job=job,traces=sha(path/'rollouts.jsonl'),order=order,
            episodes=records,decisions=count,calls=calls,training=origin,elapsed=time.monotonic()-start,
            peak=torch.cuda.max_memory_allocated()/2**20 if call else 0)))
if __name__=='__main__':run(*sys.argv[1:])

