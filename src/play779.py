"""Billed AgentBoard trajectories, without an oracle or a substitute for an invalid reply."""
import sqlite3,sys,os,time,itertools,collections,json
import fit778 as fit
from fit778 import ROOT,Path,hx,sha,put,load,config,t,panel,gen,src,env
from menu777 import board,frame,grid,c
OUT=ROOT/'results/program/779'
def folder(m,v,w,j):return ROOT/'runs'/('_'.join(('play779',m,v,w,j)))
def dest(m,v,w):return OUT/m/v/w
def valid(m,v,w):
    assert (m=='fixed'and v=='first'and w=='IT')or(m in ('olmo7','olmo1')and v in src.VARIANTS and
        (w=='NR'or w=='HM'and v in ('R','B')or w in ('N','R','H','M')))
def pins(m):
    k='olmo7'if m=='fixed'else m
    sig=fit.pins(k)
    paths=[Path(__file__),Path(fit.__file__),ROOT/'src/open526.py']
    if m!='fixed':paths.append(fit.dest(m)/'checked.json')
    for p in paths:sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def ref(m,v,w,j):
    d=folder(m,v,w,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(m)and z['model']==m and z['weights']==v and z['views']==w
    assert z['paths']==sha(d/'trajectories.jsonl')
    if m!='fixed':
        f,trained,s=fit.access(m)
        s0=load(d/'environment.json')
        assert z['history']==s and z['adapter']==trained['adapters'][v]==sha(fit.weight(f,v))
        assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
        assert s0['seed']==src.SEED and s0['model']==load(ROOT/'env'/(m+'.json')) and s0['rank']==8
    return d,z
def access(m,v,w):
    f=dest(m,v,w)/'checked.json';r=load(f)
    d,z=ref(m,v,w,r['job'])
    assert r['digest']==sha(d/'sealed.json')and r['stats']==sha(f.parent/'outcomes.json')
    return load(f.parent/'outcomes.json'),z,sha(f)
def runtime(m,v,mode,d,meta):
    if m=='fixed':return None,None
    if mode=='verify':return None,panel.FixedSize(t.tokenizer(m))
    import torch
    from schoollm import loadweights
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    path,training,h=fit.access(m);weights=fit.weight(path,v)
    a=config(m,v)
    meta.update(history=h,adapter=sha(weights))
    assert meta['adapter']==training['adapters'][v]
    r=t.actor(m,d,a.seed,a.lr)
    r.reset();loadweights(r,weights);r.net.eval()
    loaded=load_file(str(weights),device='cpu')
    for k,b in r.net.named_parameters():
        if b.requires_grad:assert torch.equal(b.detach().cpu(),loaded.pop(k))
    assert not loaded
    return r,r.tok
def metric(b,w,actions,y):
    n=len(actions);first=actions[0]
    assert y['queries']==n and y['actions']==2*n and 1<=n<=25
    assert y['valid']==n+sum(r['accepted']for r in actions)
    assert bool(y['win'])==bool(y['reward']>0)
    assert sum(r['legal']for r in actions)==sum(r['accepted']for r in actions)
    model=w not in 'IT'
    v=dict(**y,view=w,cmds=n,calls=n*int(model),won12=int(y['win']and n<=12),first_cmd=hx(first['cmd']),
       first_context=first['public'],first_top=first['top'],first_move=first['moved'],first_accept=first['legal'],
       first_rule=first['rule'],first_reply=first['follows'],first_initial=first['active'],first_picked=first['ranked'])
    v.update({k:sum(a[k]for a in actions)for k in ('inputs','outputs','legal','moved','top','rule','memory','active',
              'follows','ranked','varied','visits','exits','silent')})
    # Keep simulator counters distinct from the high-level action log.
    assert v['silent']==b.silent and v['exits']==int(y['terminal']or y['truncated'])
    return v
def play(keys,model,v,w,doc,guard,cls,r,tr,paths=None):
    check=paths is not None
    games={};tape={};past={};all_keys={}
    try:
        for key,view in itertools.product(keys,w):
            uid=hx(key)+'.'+view
            game=env.Board(key,guard,cls,check)
            board.authorize(game,doc)
            assert uid not in games
            games[uid]=game;tape[uid]=[];past[uid]=[];all_keys[uid]=(key,view)
        if check:assert set(paths)==set(games)
        for step in range(25):
            msg={};plans={};commands={}
            for u,b in games.items():
                if b.done:continue
                key,view=all_keys[u]
                q=b.goal;p=past[u];obs,menu=b.panel()
                assert len(p)==step
                base=src.neutral(q,obs,menu,p);rec=src.recommend(q,obs,menu,p,1)
                ranked=src.order(base,rec,'R')
                chosen=src.order(base,rec,view)if model!='fixed'else ranked if view=='I'else base
                assert sorted(base)==sorted(chosen)and set(base)<=set(menu)
                plans[u]=obs,menu,base,rec,ranked,chosen
                if model=='fixed':
                    commands[u]=chosen[0]if view=='I'else board.simple(q,obs,menu,p,'T')
                    assert commands[u]in base
                else:msg[u]=src.message(q,obs,p,chosen)
            if not plans:break
            if msg and not check:out=gen.greedy(r,msg,cap=16,budget=28672)
            for u,(obs,menu,base,rec,ranked,options)in plans.items():
                b=games[u];key,view=all_keys[u];p=past[u];g=b.goal;outcome=None
                if model=='fixed':
                    cmd=commands[u];inputs=outputs=0
                else:
                    outcome=paths[u]['actions'][step]['raw']if check else out[u]
                    if check:
                        text=gen.check(tr,msg[u],outcome,16)
                        if base!=options:
                            left=gen.prepare(tr,src.message(g,obs,p,base));right=gen.prepare(tr,msg[u])
                            assert len(left)==len(right)and collections.Counter(left)==collections.Counter(right)
                    else:text=gen.decoded(tr,outcome)
                    inputs=outcome['tokens'];outputs=len(outcome['seq'])
                    cmd=board.parser.command(text)
                ok=cmd in options
                sent=cmd if ok else 'invalid 776'
                b.command(sent)
                accept=int(b.log[-1]['valid']);assert accept==int(ok)
                act=rec['r']or rec['m']
                data=dict(cmd=sent,raw=outcome,inputs=inputs,outputs=outputs,legal=int(ok),accepted=accept,
                   public=hx([g,obs,menu,p]),list_id=hx(options),top=int(sent==options[0]),
                   moved=int(base!=options),ranked=int(sent==ranked[0]),follows=int(act is not None and sent==act),
                   rule=int(rec['r']is not None),memory=int(rec['m']is not None),active=int(act is not None),advice=hx(rec),
                   visits=int(view in ('M','R','I')and(view=='M'or rec['r']is None)),
                   varied=int(base!=ranked),exits=int(b.done),silent=int(len(b.response)==0))
                if check:assert data==paths[u]['actions'][step],(u,step)
                tape[u].append(data)
                p.append(dict(obs=obs,menu=menu,cmd=sent))
        records={};results=[]
        for u,b in games.items():
            key,view=all_keys[u];y=b.finish()
            records[u]=dict(result=y,actions=tape[u])
            if check:
                assert records[u]==paths[u]
                meta=doc['entries'][b.hash]
                results.append(dict(model=model,weights=v,level=key[0],seed=key[1],group=meta['group'],
                                   familiar=meta['familiar'],conventional=meta['conventional'],same_initial=meta['same_initial'],
                                   **metric(b,view,tape[u],y)))
        return records,results
    finally:
        for b in games.values():b.close()

def run(mode,*args):
    j=job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    assert mode in ('play','verify')
    check=mode=='verify'
    if check:j,*args=args
    m,v,w=args;valid(m,v,w)
    sig=pins(m);meta={}
    plan=load(src.loc('olmo7'if m=='fixed'else m))
    assert plan['programs']==src.inventory()
    if check:
        d,z=ref(m,v,w,j)
    else:
        d=folder(m,v,w,j);d.mkdir(exist_ok=False,parents=True)
        if m!='fixed':meta['code']=panel.snapshot(d,sig)
    r,tr=runtime(m,v,mode,d,meta)
    _,doc,_=env.read()
    stream=env.entries(doc['groups']);assert len(stream)==len(set(stream))==896
    rows=[];groups=[]
    path=d/'trajectories.jsonl'
    with path.open('r'if check else'x')as f,grid.world()as (guard,cls):
        for a in range(0,len(stream),112):
            subset=stream[a:a+112]
            old=json.loads(f.readline())if check else None
            records,results=play(subset,m,v,w,doc,guard,cls,r,tr,old)
            if check:rows.extend(results)
            else:
                print(json.dumps(records,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f);f.flush()
            rec=dict(offset=a,n=len(records),digest=hx(records),
               actions=sum(x['result']['actions']for x in records.values()),
               inputs=sum(q['inputs']for x in records.values()for q in x['actions']),
               outputs=sum(q['outputs']for x in records.values()for q in x['actions']))
            groups.append(rec)
            print(mode,m,v,w,a,len(records),rec['actions'],rec['inputs'],rec['outputs'],round(time.monotonic()-tic,2),flush=True)
        if check:assert not f.read().strip()
    assert sig==pins(m)
    if check:
        if tr is not None:tr.check()
        assert z['blocks']==groups and len(rows)==896*len(w)
        out=dest(m,v,w);out.mkdir(parents=True,exist_ok=False)
        print('verified',put(out/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),stats=put(out/'outcomes.json',rows),
             elapsed=time.monotonic()-tic)),flush=True)
        assert access(m,v,w)[0]==rows
    else:
        if m!='fixed':meta['env']=sha(d/'environment.json')
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,model=m,weights=v,views=w,blocks=groups,paths=sha(path),
              elapsed=time.monotonic()-tic,**meta)),flush=True)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
