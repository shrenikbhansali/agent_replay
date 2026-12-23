"""Act on every illegal proposal, with no change before the first such proposal."""
import contextlib,os,sys,sqlite3,json,gzip
from pathlib import Path
import guard1157 as g
import same1198 as w
from same1198 import l,a,b,VIEWS,adapter_digest
from bxproof import ROOT,sha,load,freeze,read,tasks,confirm
from trace499 import hx
OUT=ROOT/'results/program/1211'
PLAN=ROOT/'notes/1211_pre.md'
def original(args):
    tag,parent=args
    t,=[t for t in tasks([tag],'same1198')if t['job']==parent]
    x,meta=confirm(w.OUT,t)
    assert x['args']==t['args']and t['gpu']=='h100'
    spec=w.verify_args(x['args'])
    assert spec[2]==meta['seed']and spec[6]=='common'and spec[7]in VIEWS
    return spec,x,w.OUT/parent
def pins(args,spec,record):
    tag,parent=args;env,m,_,donor=spec[:4]
    p=w.pins(env,m,donor)
    assert p==record['pins']
    refs=[ROOT/'jobs'/(tag+'.json'),w.OUT/parent/'checked.json',Path(g.__file__),
          ROOT/'src/bxproof.py',PLAN,Path(__file__)]
    return {**p,**{str(f.relative_to(ROOT)):sha(f)for f in refs}}
def reference(env,src,view):
    return read(src/(view+'.jsonl'))if env=='alf'else b.b.readrows(src/(view+'.jsonl.gz'))
def fixmenu(tk,menu,goal):
    def encode(cmd):
        y=l.c.encode(tk,cmd)
        if len(y)>=b.b.OUTPUT or tk.eos_token_id in y:return False
        if l.c.decoded(tk,y)!=cmd:return False
        return b.b.parse(tk,y+[tk.eos_token_id],menu)==(cmd,True)
    clicks=[b.w.click(k)for k in menu['clickables']if k!='search'and encode(b.w.click(k))]
    text=b.w.norm(b.w.stripped(goal))or b.w.norm(goal)
    for query in [text,text.split()[0]]:
        cmd='search['+query+']'
        if encode(cmd):return sorted(set(clicks+[cmd]))
    assert clicks
    return sorted(set(clicks))
@contextlib.contextmanager
def limit(cap):
    old=g.s.CAP
    try:
        g.s.CAP=cap
        yield
    finally:g.s.CAP=old
def decide(tk,r,turn,active,xs,menus,cap,parse,options,prior,edited,check):
    raw={i:prior[i]['steps'][turn]['ids'] for i in active if i not in edited}
    fresh=[i for i in active if i in edited]
    if fresh:
        if r is None:
            raw.update({i:check[i]['steps'][turn]['raw']for i in fresh})
        else:raw.update(dict(zip(fresh,l.generate(r,[xs[i]for i in fresh],cap=cap),strict=True)))
    actions={i:parse(raw[i],menus[i])for i in active}
    bad=[i for i in active if not actions[i][1]]
    final=raw.copy()
    for i in active:
        if i not in edited:
            step=prior[i]['steps'][turn]
            assert hx(xs[i])==step['prompt'] and actions[i]==(step['cmd'],step['legal'])
    if bad:
        choices=[options(i,menus[i])for i in bad]
        with limit(cap):
            corrected=([check[i]['steps'][turn]['ids']for i in bad]if r is None else
                       g.constrained(r,[xs[i]for i in bad],choices))
            for i,ids,menu in zip(bad,corrected,choices,strict=True):
                c,legal=parse(ids,menus[i])
                assert legal and c in menu and list(g.command(tk,c))==ids
                final[i]=ids
                actions[i]=(c,legal)
            edited.update(bad)
    return {i:a[0]for i,a in actions.items()},raw,final,set(bad)
def before(prior,edited,states,turn):
    for i,x in states.items():
        if i not in edited:assert hx(x)==prior[i]['steps'][turn]['before']
def after(prior,edited,i,turn,x):
    if i not in edited:assert hx(x)==prior[i]['steps'][turn]['after']
def alf(client,keys,tk,r,view,prior,check):
    state=client.reset(keys)
    intro={i:x[0]for i,x in state.items()}
    hist={i:[]for i in state};steps=[[]for _ in keys];edited=set()
    def parse(y,m):
        c=a.s.action(tk,y)
        return c,c in m
    for turn in range(50):
        active=[i for i,y in state.items()if not y[-1]]
        if not active:break
        before(prior,edited,{i:state[i]for i in active},turn)
        _,seq=a.s.prompts(tk,[(intro[i],hist[i],state[i][1])for i in active],view)
        xs=dict(zip(active,seq,strict=True));menus={i:state[i][1]for i in active}
        actions,raw,final,bad=decide(tk,r,turn,active,xs,menus,a.s.CAP,parse,lambda i,m:m,prior,edited,check)
        nxt=client.step(actions)
        for i,c in actions.items():
            after(prior,edited,i,turn,nxt[i])
            assert c in menus[i]
            hist[i].append((c,nxt[i][0]))
            steps[i].append(dict(prompt=hx(xs[i]),tokens=len(xs[i]),before=hx(state[i]),ids=final[i],raw=raw[i],
                            cmd=c,legal=True,intervened=i in bad,after=hx(nxt[i])))
            state[i]=nxt[i]
    assert len(edited)==len(keys)
    return [dict(key=hx(k),family=a.h.parts(k)[0],room=a.h.parts(k)[1],win=bool(state[i][-1]),steps=steps[i])
            for i,k in enumerate(keys)]
def shop(client,keys,tk,r,view,prior,check):
    goals=b.target()
    seq=[[v]for v in client.start(keys)]
    cmds=[[]for _ in keys];steps=[[]for _ in keys];edited=set()
    for turn in range(b.b.CAP):
        active=[i for i in range(len(keys))if not seq[i][-1][-1]]
        if not active:break
        before(prior,edited,{i:seq[i][-1]for i in active},turn)
        states=[b.b.observation(goals[keys[i]],cmds[i],seq[i])for i in active]
        msgs,limits=b.b.prepare(tk,states,[view=='cue']*len(active))
        xs=dict(zip(active,l.inputs(tk,msgs),strict=True))
        assert max(map(len,xs.values()))+b.b.OUTPUT<=4096
        menus={i:seq[i][-1][1]for i in active}
        actions,raw,final,bad=decide(tk,r,turn,active,xs,menus,b.b.OUTPUT,lambda y,m:b.b.parse(tk,y,m),
                          lambda i,m:fixmenu(tk,m,goals[keys[i]]),prior,edited,check)
        nxt=client.step(actions)
        for i,x,bound in zip(active,states,limits,strict=True):
            c=actions[i];suggestion=x['suggestion']
            after(prior,edited,i,turn,nxt[i])
            assert b.b.parse(tk,final[i],menus[i])==(c,True)
            steps[i].append(dict(prompt=hx(xs[i]),tokens=len(xs[i]),before=hx(seq[i][-1]),ids=final[i],raw=raw[i],
                         cmd=c,legal=True,intervened=i in bad,after=hx(nxt[i]),suggested=bool(suggestion),
                         agrees=bool(suggestion and c.lower()==b.w.click(suggestion)),limit=bound))
            seq[i].append(nxt[i]);cmds[i].append(c)
    assert len(edited)==len(keys)
    return [dict(key=hx(k),reward=seq[i][-1][2],settled=seq[i][-1][-1],steps=steps[i])for i,k in enumerate(keys)]
def affected(row):return any(not s['legal']for s in row['steps'])
def reconstruct(parent,new):
    it=iter(new)
    out=[next(it)if affected(row)else row for row in parent]
    assert next(it,None)is None
    assert [z['key']for z in out]==[z['key']for z in parent]and not any(map(affected,out))
    return out
def episodes(env,tk,r,src,node,view):
    orig=reference(env,src,view)
    full=a.u.panels()[0]if env=='alf'else list(b.target())
    assert list(map(hx,full))==[z['key']for z in orig]
    subset=[k for k,z in zip(full,orig,strict=True)if affected(z)]
    prior=[x for x in orig if affected(x)]
    dest=node/(view+'.jsonl.gz')
    expected=b.b.readrows(dest)if r is None else []
    new=[]
    if subset:
        width=40 if env=='alf'else 48
        obj=a.h.pool(3,subset)if env=='alf'else b.w.shop()
        with obj as client:
            for j in range(0,len(subset),width):
                s=slice(j,j+width)
                chunk=(alf if env=='alf'else shop)(client,subset[s],tk,r,view,prior[s],expected[s])
                if r is None:assert chunk==expected[s]
                new.extend(chunk)
                print(view,len(new),len(subset),flush=True)
        if env=='shop':
            stats=b.b.metrics(new)
            assert client.summary['n']==len(new)and client.summary['actions']==stats['actions']
            assert client.summary.get('settled',0)==stats['checkout']
    if r is None:assert new==expected
    else:
        with gzip.open(dest,'xt',compresslevel=3)as out:
            for rec in new:print(json.dumps(rec,separators=(',',':')),file=out)
    rows=reconstruct(orig,new)
    metrics=a.s.metrics(rows)if env=='alf'else b.b.metrics(rows)
    altered=[s for v in new for s in v['steps']if s['intervened']]
    count=dict(affected=len(new),repairs=len(altered),extra_prompt=sum(s['tokens']for s in altered),
               discarded_response=sum(len(s['raw'])for s in altered))
    assert count['repairs']>=count['affected']
    return metrics,count,dest.name
def run(args,job,check):
    spec,record,src=original(args)
    env,m,seed=spec[:3]
    if not check:w.r97.setup('strict')
    w.configure(env,m)
    lock=pins(args,spec,record)
    node=OUT/job
    r,tk,state=w.init(node,m,seed,record['budget'],check)
    meta=load(node/'environment.json')
    assert meta['seed']==seed and meta['device']==record['device']
    assert meta['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=w.fit_data(tk,record['args'])
    assert ds==record['training']
    w.learn(r,node,xs,state);assert state==record['state']
    print('weights',state,flush=True)
    metrics={};audits={};files=['environment.json','bill.json']
    for view in VIEWS:
        summary,audit,name=episodes(env,tk,r,src,node,view)
        metrics[view]=summary;audits[view]=audit;files.append(name)
        print(view,audit,summary,flush=True)
        if r is not None:assert state['after']==adapter_digest(r)
    assert pins(args,spec,record)==lock
    info=dict(job=job,args=args,source=record['args'],training=ds,state=state,audit=audits,
              device=meta['device'],pins=lock,metrics=metrics,digests={n:sha(node/n)for n in files})
    if check:
        assert info==load(node/'complete.json')and os.environ['SLURM_JOB_ID']!=job
        freeze(node/'checked.json',dict(info,receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
