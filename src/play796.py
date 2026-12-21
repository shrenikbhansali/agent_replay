"""Greedy numbered-menu play. Every proposed command is charged and independently replayed."""
import sqlite3,sys,os,time,itertools,collections,json
import fit795 as fit
import play779 as prev
from fit795 import ROOT,Path,hx,sha,put,load,config,t,panel,gen,src,env
from address794 import board,frame,grid,c,base
OUT=ROOT/'results/program/796'
def folder(m,f,v,w,j):return ROOT/'runs'/('_'.join(('play796',m,f,v,w,j)))
def dest(m,f,v,w):return OUT/m/f/v/w
def valid(m,f,v,w):
    assert m in ('olmo7','olmo1')and f in src.FORMS and v in src.VARIANTS
    assert w in ('N','R','NR')or(w in ('PC','P','C')and v in 'NR')
def pins(m,f):
    sig=fit.pins(m)
    paths=[Path(__file__),Path(fit.__file__),Path(prev.__file__),ROOT/'src/open526.py',fit.dest(m,f)/'checked.json']
    for p in paths:sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def ref(m,f,v,w,j):
    d=folder(m,f,v,w,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(m,f)and z['model']==m and z['form']==f and z['weights']==v and z['views']==w
    assert z['paths']==sha(d/'trajectories.jsonl')
    src0,trained,s=fit.access(m,f)
    e=load(d/'environment.json')
    assert z['history']==s and z['adapter']==trained['adapters'][v]==sha(fit.weight(src0,v))
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    assert e['model']==load(ROOT/'env'/(m+'.json'))and e['seed']==src.SEED and e['rank']==8 and e['target']=='full'
    return d,z
def access(m,f,v,w):
    p=dest(m,f,v,w)/'checked.json';r=load(p)
    d,z=ref(m,f,v,w,r['job'])
    assert r['digest']==sha(d/'sealed.json')and r['stats']==sha(p.parent/'outcomes.json')
    return load(p.parent/'outcomes.json'),z,sha(p)
def runtime(m,f,v,mode,d,meta):
    if mode=='verify':return None,panel.FixedSize(t.tokenizer(m))
    import torch
    from schoollm import loadweights
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    path,training,h=fit.access(m,f);weights=fit.weight(path,v)
    a=config(m,f,v)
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
    out=prev.metric(b,w,actions,y)
    first=actions[0]
    assert first['code']in 'DI?'and out['calls']==len(actions)
    out.update(first_no=first['one'],first_code=first['code'],first_prompt=first['raw']['digest'],
        first_address=first['address'],first_book=first['book'],first_order=first['lineup'],
        first_varied=first['varied'],first_default=first['default'],first_neutral=first['neutral'])
    out.update(numbers=sum(x['code']=='I'for x in actions),texts=sum(x['code']=='D'for x in actions),
               ones=sum(x['one']for x in actions))
    assert out['numbers']+out['texts']==out['legal']
    return out
def play(keys,model,form,v,w,doc,guard,cls,r,tr,paths=None):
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
            msg={};plans={}
            for u,b in games.items():
                if b.done:continue
                key,view=all_keys[u]
                q=b.goal;p=past[u];obs,menu=b.panel()
                assert len(p)==step
                seq=base.neutral(q,obs,menu,p);rec=base.recommend(q,obs,menu,p,1)
                ranked=base.order(seq,rec,'R')
                lines,by,shown=src.display(seq,ranked,view)
                assert set(shown)==set(by)==set(seq)<=set(menu)
                plans[u]=obs,menu,seq,rec,ranked,shown,by
                msg[u]=src.message(q,obs,p,lines)
            if not plans:break
            if not check:out=gen.greedy(r,msg,cap=16,budget=28672)
            for u,(obs,menu,seq,rec,ranked,shown,by)in plans.items():
                b=games[u];key,view=all_keys[u];p=past[u];g=b.goal
                outcome=paths[u]['actions'][step]['raw']if check else out[u]
                if check:
                    text=gen.check(tr,msg[u],outcome,16)
                    if view!='N'and seq!=ranked:
                        plain=src.message(g,obs,p,src.display(seq,ranked,'N')[0])
                        left=gen.prepare(tr,plain);right=gen.prepare(tr,msg[u])
                        assert len(left)==len(right)and collections.Counter(left)==collections.Counter(right)
                else:text=gen.decoded(tr,outcome)
                inputs=outcome['tokens'];outputs=len(outcome['seq'])
                cmd,code=src.resolve(text,by)
                ok=cmd in shown
                sent=cmd if ok else 'invalid 776'
                b.command(sent)
                accept=int(b.log[-1]['valid']);assert accept==int(ok)==int(code!='?')
                act=rec['r']or rec['m']
                data=dict(cmd=sent,raw=outcome,inputs=inputs,outputs=outputs,legal=int(ok),accepted=accept,
                   public=hx([g,obs,menu,p]),list_id=hx([shown,by]),top=int(sent==shown[0]),
                   moved=int(seq!=shown),ranked=int(sent==ranked[0]),follows=int(act is not None and sent==act),
                   rule=int(rec['r']is not None),memory=int(rec['m']is not None),active=int(act is not None),advice=hx(rec),
                   visits=int(view!='N'and rec['r']is None),
                   varied=int(seq!=ranked),exits=int(b.done),silent=int(len(b.response)==0),
                   book=hx(by),lineup=hx(shown),code=code,one=int(sent==by[0]),
                   address=by.index(sent)+1 if ok else 0,default=hx(ranked[0]),neutral=hx(seq[0]))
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
                results.append(dict(model=model,form=form,weights=v,level=key[0],seed=key[1],group=meta['group'],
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
    m,form,v,w=args;valid(m,form,v,w)
    sig=pins(m,form);meta={}
    plan=load(src.loc(m))
    assert plan['programs']==src.inventory()
    if check:
        d,z=ref(m,form,v,w,j)
    else:
        d=folder(m,form,v,w,j);d.mkdir(exist_ok=False,parents=True)
        meta['code']=panel.snapshot(d,sig)
    r,tr=runtime(m,form,v,mode,d,meta)
    _,doc,_=env.read()
    stream=env.entries(doc['groups']);assert len(stream)==len(set(stream))==896
    rows=[];groups=[]
    path=d/'trajectories.jsonl'
    with path.open('r'if check else'x')as f,grid.world()as (guard,cls):
        for a in range(0,len(stream),112):
            subset=stream[a:a+112]
            old=json.loads(f.readline())if check else None
            records,results=play(subset,m,form,v,w,doc,guard,cls,r,tr,old)
            if check:rows.extend(results)
            else:
                print(json.dumps(records,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f);f.flush()
            rec=dict(offset=a,n=len(records),digest=hx(records),
               actions=sum(x['result']['actions']for x in records.values()),
               inputs=sum(q['inputs']for x in records.values()for q in x['actions']),
               outputs=sum(q['outputs']for x in records.values()for q in x['actions']))
            groups.append(rec)
            print(mode,m,form,v,w,a,len(records),rec['actions'],rec['inputs'],rec['outputs'],round(time.monotonic()-tic,2),flush=True)
        if check:assert not f.read().strip()
    assert sig==pins(m,form)
    if check:
        if tr is not None:tr.check()
        assert z['blocks']==groups and len(rows)==896*len(w)
        out=dest(m,form,v,w);out.mkdir(parents=True,exist_ok=False)
        print('verified',put(out/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),stats=put(out/'outcomes.json',rows),
             elapsed=time.monotonic()-tic)),flush=True)
        assert access(m,form,v,w)[0]==rows
    else:
        meta['env']=sha(d/'environment.json')
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,model=m,form=form,weights=v,views=w,blocks=groups,paths=sha(path),
              elapsed=time.monotonic()-tic,**meta)),flush=True)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
