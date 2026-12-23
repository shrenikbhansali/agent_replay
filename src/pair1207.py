"""Within a single optimizer step, permute two real answers at the same history."""
import os,sys,sqlite3
from pathlib import Path
import action1199 as edit
import respond1206 as probe
from action1199 import w,l,hx,ROOT,sha,load,f
from bxproof import freeze
OUT=ROOT/'results/program/1207'
PLAN=ROOT/'notes/1207_pre.md'
ARMS=('factual','reverse','half','shown','hidden')
MODES={'shown':('cue','cue'),'hidden':('none','none')}
SEED={'alf':116800,'shop':119100}
def pins(env,m,donor):
    return {**edit.pins(env,m,donor),**probe.pins([env,m,'base','na','na'],None),
            **{str(p.relative_to(ROOT)):sha(p)for p in (Path(__file__),PLAN)}}
def parse(args):
    env,m,k,donor,arm,change=args
    assert change in ARMS and m in ('o37','qwen3')and k in ('1','2','3')
    seed=SEED[env]+int(k)
    w.verify_args([env,m,seed,donor,arm,'cue','common','cue'])
    return env,m,seed,donor,arm,change
def flat(xs):
    return [p for row in xs for p in row]
def pack(tk,args):
    env,m,seed,donor,arm,change=parse(args)
    chosen,both,stats=f.choose(env,donor,arm,'cue',seed,'half'if change=='half'else'swap')
    eligible=set(chosen)
    if change=='half':
        eligible,_,_=f.choose(env,donor,arm,'cue',seed,'swap')
    if change not in ('reverse','half'):chosen=set()
    data=[];sources=[]
    for v,mode in zip(('cue','none'),MODES.get(change,('cue','none')),strict=True):
        xs,ds=f.g.training(tk,env,seed,donor,arm,'common',v,mode)
        data.append(flat(xs));sources.append(ds)
    a,b=sources
    assert all(a[key]==b[key]for key in ('keys','games','order'))
    seen=set();items=[];keyset=[];unaffected=[]
    for (k,x,y,p),(t,z,q,mass)in zip(*data,strict=True):
        assert k==t and k not in seen and p==mass==1
        seen.add(k)
        if k in eligible:
            i,j=(both[v][k]for v in ('cue','none'))
            assert i['state']==j['state']and i['content']==j['content']and i['legal']and i['agreement']and not j['agreement']
            assert (x==z)==(change in MODES)and y!=q
            for text,v in ((i['target'],y),(j['target'],q)):
                assert v[-1]==tk.eos_token_id
                for prompt in (x,z):assert l.c.decoded(tk,prompt+v[:-1]).endswith(text)
        r,s=(q,y)if k in chosen else(y,q)
        assert sorted((r,s))==sorted((y,q))and (r!=y)==(k in chosen)
        keyset.append((k,x,z,sorted((r,s))))
        if k not in eligible:unaffected.append((k,x,y,z,q))
        items.extend([('A/'+k,x,r,p),('I/'+k,z,s,mass)])
    assert chosen<=eligible<=seen and len(eligible)==stats['inventory']['eligible']
    rows=[items[i:i+8]for i in range(0,len(items),8)]
    assert all(len(row)%2==0 for row in rows)
    for row in rows:
        for i in range(0,len(row),2):assert row[i][0][2:]==row[i+1][0][2:]
    bill=l.summarize(rows)
    assert all(bill[k]==a['stats'][k]+b['stats'][k]for k in ('n','inp','out','mass','nonzero'))
    assert bill['steps']==(bill['n']+7)//8
    # Produce separately verifiable signatures for boundaries, marginal distributions and pairing.
    boundaries=[[k[2:]for k,_,_,_ in j[::2]]for j in rows]
    prompts=[[(k,seq)for k,seq,_,_ in j]for j in rows]
    labels=[[sorted([j[i][2],j[i+1][2]])for i in range(0,len(j),2)]for j in rows]
    facts=dict(marginals=hx(keyset),batches=hx(boundaries),prompts=hx(prompts),targets=hx(labels),
               rest=hx(unaffected),source=[s['inputs']for s in sources],eligible=len(eligible),games=a['games'],
               decisions=stats['inventory']['states'],stats=bill)
    return rows,dict(fixed=facts,history=hx(rows),change=change,exchanges=len(chosen),selected=hx(sorted(chosen)),
              swapped_states=len({both['cue'][k]['state']for k in chosen}))
def test(env,m):
    w.configure(env,m)
    tk=l.c.get_tokenizer(m)
    fixed=None;line=None;unique=set()
    for variant in ARMS:
        args=[env,m,'1','o37','A',variant]
        _,ds=pack(tk,args)
        z=ds['fixed']
        assert z['eligible']==(53 if env=='alf'else 56)
        if fixed is None:fixed=z
        if variant not in MODES:assert fixed==z
        assert all(z[k]==fixed[k]for k in ('targets','batches','eligible'))
        assert ds['history']not in unique
        unique.add(ds['history'])
        print(env,m,variant,z['stats'],ds['exchanges'],ds['swapped_states'],flush=True)
    print('sources',hx(pins(env,m,'o37')),flush=True)
def run(args,job,check):
    env,m,seed,donor,arm,change=parse(args)
    if not check:w.r97.setup('strict')
    w.configure(env,m)
    node=OUT/job
    lock=pins(env,m,donor)
    limit=probe.h.budget(env,m)
    r,tk,state=w.init(node,m,seed,limit,check)
    meta=load(node/'environment.json')
    assert 'H200'in meta['device']and meta['model']==m and meta['seed']==seed
    assert meta['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=pack(tk,args)
    if check:
        prior=load(node/'complete.json')
        assert prior['args']==args and prior['training']==ds and prior['pins']==lock
    print('pair',args,ds,flush=True)
    w.learn(r,node,xs,state)
    print('weights',state,flush=True)
    tests,files=probe.evaluate(node,env,tk,r,state['after'])
    summary,traces=w.score(env,node,tk,r,state['after'])
    assert lock==pins(env,m,donor)
    files+=traces+['environment.json','bill.json']
    assert len(set(files))==len(files)
    info=dict(job=job,args=args,pins=lock,training=ds,state=state,metrics=summary,probe=tests,budget=limit,
              device=meta['device'],digests={v:sha(node/v)for v in files})
    if check:
        assert prior==info and job!=os.environ['SLURM_JOB_ID']
        freeze(node/'checked.json',dict(info,receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test(*sys.argv[2:])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
