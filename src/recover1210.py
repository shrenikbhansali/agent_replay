"""One recorded recommendation, then complete episodes with the regular helper."""
import os,sys,sqlite3,json,gzip,contextlib
from pathlib import Path
import respond1206 as u
import pair1207 as q
from respond1206 import ROOT,l,w,e,a,b,sha,load,hx,freeze,adapter_digest
from bxproof import tasks,confirm
OUT=ROOT/'results/program/1210'
PLAN=ROOT/'notes/1210_pre.md'
BACKENDS={'match':('respond1206',u,'h100'),'pair':('pair1207',q,'h200')}
def origin(args):
    group,tag,job,alt=args;assert alt in ('left','right')
    worker,mod,gpu=BACKENDS[group]
    task,=[x for x in tasks([tag],worker)if x['job']==job]
    src,meta=confirm(mod.OUT,task)
    assert task['gpu']==gpu and task['args']==src['args']
    env,m=task['args'][:2]
    if group=='match':assert task['args'][2]=='match'
    return env,m,meta['seed'],src,mod.OUT/job
def pins(args,src):
    group,tag,job,alt=args;env,m=src['args'][:2]
    if group=='match':
        seed,history=u.ref(src['args'])
        assert seed==load(u.OUT/job/'environment.json')['seed']
        assert src['pins']==u.pins(src['args'],history)
    else:assert src['pins']==q.pins(env,m,src['args'][3])
    refs=[Path(__file__),PLAN,Path(u.__file__),Path(q.__file__),ROOT/'jobs'/(tag+'.json'),
          ROOT/'src/bxproof.py',BACKENDS[group][1].OUT/job/'checked.json']
    return {**src['pins'],**{str(p.relative_to(ROOT)):sha(p)for p in refs}}
def train_data(args,src,tk,seed):
    if args[0]=='match':
        seed0,history=u.ref(src['args']);assert seed0==seed
        result=u.dataset(tk,src['args'],seed,history)
    else:
        result=q.pack(tk,src['args'])
    assert result[1]==src['training']
    return result
def starts(env,node,src,tk,choice):
    samples=e.payload(env)
    baseline=load(node/(choice+'.json'))
    ids,options,cap=u.prompts(env,tk,samples,choice)
    assert hx(ids)==baseline['prompts']
    assert hx([r['key']for r in samples])==baseline['keys']
    assert len(samples)==len(options)==len(ids)==len(baseline['tokens'])
    deployment=[]
    for i,(item,x,y,cmds)in enumerate(zip(samples,ids,baseline['tokens'],options,strict=True)):
        assert 0<len(y)<=cap
        menu=item['context']['menu']
        if env=='alf':
            command=a.s.action(tk,y);legal=command in menu;canon=command
        else:
            command,legal=b.b.parse(tk,y,menu);canon=command.lower()
        assert hx(canon)==baseline['responses'][i]
        assert baseline['counts'][i]==[int(legal),*[int(canon==c)for c in cmds]]
        deployment.append(dict(key=item['key'],x=x,y=y,cmd=command,legal=legal,task=item,
                               matched=canon==cmds[u.VIEWS.index(choice)-1]))
    return deployment
def eligible(env):
    status=e.records(env)
    items=a.u.panels()[0]if env=='alf'else b.target()
    assert [hx(v)for v in items]==[r['key']for r in status]
    return [k for k,row in zip(items,status,strict=True)if row['status']=='eligible']
def generate(r,xs,cap,turn,active,alias,ref,expected):
    if r is None:
        return {i:expected[i]['steps'][turn]['ids']for i in active}
    output={i:ref[i]['steps'][turn]['ids']for i in active if i in alias}
    jobs=[i for i in active if i not in alias]
    if jobs:
        idx={i:j for j,i in enumerate(active)}
        ans=l.generate(r,[xs[idx[i]]for i in jobs],cap=cap)
        output.update(dict(zip(jobs,ans,strict=True)))
    return output
def alf(env,keys,rows,r,tk,alias,ref,expected):
    s=env.reset(keys);initial={i:y[0]for i,y in s.items()}
    assert all(hx(s[i])==row['task']['start']and hx(keys[i])==row['key']for i,row in enumerate(rows))
    hist={i:[]for i in s};traces=[[]for i in keys]
    for turn in range(50):
        active=[i for i in s if not s[i][-1]]
        if not active:break
        if turn==0:
            xs=[rows[i]['x']for i in active]
            ys={i:rows[i]['y']for i in active}
        else:
            _,xs=a.s.prompts(tk,[(initial[i],hist[i],s[i][1])for i in active],'cue')
            ys=generate(r,xs,a.s.CAP,turn,active,alias,ref,expected)
        acts={i:a.s.action(tk,ys[i])for i in active}
        nxt=env.step(acts)
        for i,x in zip(active,xs,strict=True):
            c=acts[i]
            if turn==0:assert c==rows[i]['cmd']
            hist[i].append((c,nxt[i][0]))
            traces[i].append(dict(prompt=hx(x),tokens=len(x),before=hx(s[i]),ids=ys[i],cmd=c,
                                  legal=c in s[i][1],after=hx(nxt[i])))
            s[i]=nxt[i]
    return [dict(key=hx(k),family=a.h.parts(k)[0],room=a.h.parts(k)[1],win=bool(s[i][-1]),steps=traces[i])
            for i,k in enumerate(keys)]
def shop(env,keys,rows,r,tk,alias,ref,expected):
    goals=b.target()
    init=env.start(keys)
    searches={i:'search['+(b.w.norm(b.w.stripped(goals[k]))or b.w.norm(goals[k]))+']'for i,k in enumerate(keys)}
    first=env.step(searches)
    seq=[[t,first[i]]for i,t in enumerate(init)]
    cmds=[[searches[i]]for i in range(len(keys))]
    traces=[]
    for i,row in enumerate(rows):
        task=row['task']
        assert hx(keys[i])==row['key'] and hx(init[i])==task['start']and hx(first[i])==task['after']
        assert hx(b.b.observation(goals[keys[i]],cmds[i],seq[i]))==hx(task['context']['obs'])
        traces.append([dict(ids=[],prompt=None,tokens=0,before=task['start'],after=task['after'],cmd=searches[i],
                            legal=True,suggested=False,agrees=False,limit=None)])
    for turn in range(1,b.b.CAP):
        active=[i for i in range(len(keys))if not seq[i][-1][-1]]
        if not active:break
        if turn==1:
            xs=[rows[i]['x']for i in active];limits=[None]*len(active)
            ys={i:rows[i]['y']for i in active};states=None
        else:
            states=[b.b.observation(goals[keys[i]],cmds[i],seq[i])for i in active]
            prompts,limits=b.b.prepare(tk,states,[True]*len(active))
            xs=l.inputs(tk,prompts);assert max(map(len,xs))+b.b.OUTPUT<=4096
            ys=generate(r,xs,b.b.OUTPUT,turn,active,alias,ref,expected)
        actions={i:b.b.parse(tk,ys[i],seq[i][-1][1])for i in active}
        nxt=env.step({i:action[0]for i,action in actions.items()})
        for j,(i,x,limit)in enumerate(zip(active,xs,limits,strict=True)):
            c,legal=actions[i]
            if turn==1:
                assert c==rows[i]['cmd']
                offered=True;match=rows[i]['matched']
            else:
                sug=states[j]['suggestion'];offered=bool(sug);match=bool(sug and c.lower()==b.w.click(sug))
            traces[i].append(dict(ids=ys[i],prompt=hx(x),tokens=len(x),before=hx(seq[i][-1]),after=hx(nxt[i]),
                                  cmd=c,legal=legal,suggested=offered,agrees=match,limit=limit))
            seq[i].append(nxt[i]);cmds[i].append(c)
    return [dict(key=hx(k),reward=seq[i][-1][2],settled=seq[i][-1][-1],steps=traces[i])for i,k in enumerate(keys)]
def validate(env,out,ref,alias):
    i=int(env=='shop')
    for j,(a0,b0)in enumerate(zip(out,ref,strict=True)):
        x,y=a0['steps'],b0['steps']
        assert a0['key']==b0['key']and x[:i]==y[:i]
        assert x[i]['before']==y[i]['before']and x[i]['prompt']!=y[i]['prompt']
        assert (x[i]['cmd']==y[i]['cmd'])==(j in alias)
        if j in alias:
            assert x[i]['after']==y[i]['after']and x[i+1:]==y[i+1:]
            for key in ('win',)if env=='alf'else('reward','settled'):assert a0[key]==b0[key]
def episodes(node,env,keys,tk,r,frozen,src,alt,state,ncheck=False):
    keys0=eligible(env)
    assert keys0==keys or ncheck
    views=['cue',alt];traces={};metrics={};files=[]
    panels={v:starts(env,frozen,src,tk,v)[:len(keys)]for v in views}
    changed=[x['cmd']!=y['cmd'] for x,y in zip(*panels.values(),strict=True)]
    width=40 if env=='alf'else 48
    for v in views:
        dest=node/(v+'.jsonl.gz')
        prior=b.b.readrows(dest)if r is None else None
        results=[]
        engine=a.h.pool(3,keys)if env=='alf'else b.w.shop()
        with engine as client,gzip.open(dest,'rt'if r is None else'xt',compresslevel=3)as f:
            for j in range(0,len(keys),width):
                sl=slice(j,j+width)
                ref=traces['cue'][sl]if v!='cue'else None
                alias={i for i,d in enumerate(changed[sl])if not d and ref is not None}
                expected=prior[sl]if r is None else None
                out=(alf if env=='alf'else shop)(client,keys[sl],panels[v][sl],r,tk,alias,ref,expected)
                if ref is not None:validate(env,out,ref,alias)
                if r is None:assert out==expected
                else:
                    for row in out:print(json.dumps(row,separators=(',',':')),file=f)
                    f.flush()
                results.extend(out)
                won=sum(x['win']if env=='alf'else x['reward']==1 for x in results)
                print(v,len(results),won,flush=True)
        assert list(map(hx,keys))==[z['key']for z in results]
        if r is not None:assert adapter_digest(r)==state
        traces[v]=results
        stats=a.s.metrics(results)if env=='alf'else b.b.metrics(results)
        if env=='shop':
            assert client.summary['n']==len(keys)and stats['checkout']==client.summary.get('settled',0)
            assert stats['actions']==client.summary['actions']
        files.append(dest.name);metrics[v]=stats
    return metrics,files,dict(changed=sum(changed),n=len(changed),eligibility=hx(keys),turn=int(env=='shop'))
def check_inputs(args):
    group,tag,job,alt=args
    env,m,seed,src,frozen=origin(args)
    w.configure(env,m)
    tk=l.c.get_tokenizer(m)
    keys=eligible(env)
    xs,training=train_data(args,src,tk,seed)
    both=[starts(env,frozen,src,tk,v)for v in ('cue',alt)]
    assert [s['key']for s in both[0]]==[s['key']for s in both[1]]==list(map(hx,keys))
    print('checked',args,len(xs),len(keys),sum(x['cmd']!=y['cmd']for x,y in zip(*both,strict=True)),hx(pins(args,src)))
def run(args,job,check):
    env,m,seed,src,frozen=origin(args)
    if not check:w.r97.setup('strict')
    w.configure(env,m)
    lock=pins(args,src)
    node=OUT/job
    r,tk,state=w.init(node,m,seed,src['budget'],check)
    meta=load(node/'environment.json')
    assert (meta['model'],meta['seed'],meta['device'])==(m,seed,src['device'])
    assert meta['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=train_data(args,src,tk,seed)
    if check:
        prior=load(node/'complete.json')
        assert prior['training']==ds and prior['args']==args and prior['pins']==lock
    w.learn(r,node,xs,state);assert state==src['state']
    print('matching weights',args,state,flush=True)
    metrics,paths,condition=episodes(node,env,eligible(env),tk,r,frozen,src,args[-1],state['after'])
    assert lock==pins(args,src)
    info=dict(job=job,args=args,training=ds,source=src['args'],condition=condition,pins=lock,
              metrics=metrics,state=state,device=meta['device'],digests={k:sha(node/k)for k in ['environment.json','bill.json',*paths]})
    if check:
        assert info==prior and job!=os.environ['SLURM_JOB_ID']
        freeze(node/'checked.json',dict(info,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(node/'complete.json')))
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    op=sys.argv[1]
    if op=='test':check_inputs(sys.argv[2:])
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
