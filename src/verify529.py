"""Independent ScienceWorld trajectory replay with complete denominators and native endpoints."""
from free529 import *
from verify525 import choices,ALPHA,write
from seal511 import FixedSize
import statistics
def locked(m,j):
    from transformers import AutoTokenizer
    d=ROOT/'runs'/(name(m)+'_'+j)
    doc=load(d/'complete.json');keys=approved()['bank']
    assert doc['pins']==sources()and doc['cases']==hx(keys)and doc['job']==j and doc['model']==m
    assert sha(d/'games.jsonl')==doc['source'] and len(keys)==87
    assert load(d/'args.json')==dict(m=m,k=10529,tag='bank')
    assert load(d/'hashes.json')=={f.name:sha(f)for f in files()}
    assert all(sha(d/'code'/f.name)==sha(f)for f in files())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{m}.json')and env['rank']==8 and env['seed']==10529
    assert env['target']=='full'and env['choices']==choices(m)and env['ids']==ALPHA['ids'][m]
    tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
    return d,doc,keys,FixedSize(tr)
def replay(w,tr,block,raw):
    init=w.reset(block);assert len(init)==len(block)==len(raw)
    g={i:q for i,(q,_)in init.items()};state={i:y for i,(_,y)in init.items()}
    hist={i:[]for i in state};errors=[]
    for i,(r,p)in enumerate(zip(raw,block)):
        assert r['case']==hx(p)
        if hx(g[i])!=r['goal']or link(state[i])!=r['first']:errors.append([i,-1,'initial'])
    for t in range(50):
        todo={i:r['events'][t]for i,r in enumerate(raw)if t<len(r['events'])}
        if not todo:break
        tokens={i:range(x['rec']['tokens'])for i,x in todo.items()}
        for ks in groups(tokens,24,24576):
            assert all(len(tokens[ks[-1]])==todo[i]['rec']['padded']for i in ks)
            assert all(max(len(todo[k]['rec']['seq'])for k in ks)==todo[i]['rec']['decwidth']for i in ks)
        done={row[0]for row in errors}
        actions={}
        for i,r in todo.items():
            if i in done:continue
            text,clip=prompt(g[i],subset(state[i]),hist[i]);assert r['clip']==clip and r['at']==t
            cmd=action(check(tr,text,r['rec']))
            assert cmd==r['cmd'] and r['canonical']==int(cmd in state[i]['menu'])
            actions[i]=cmd
        if not actions:break
        fresh=w.step(actions)
        for i,y in fresh.items():
            ev=todo[i]
            fields=link(y);fields['same']=int(subset(y)==subset(state[i]))
            changed=[k for k,v in fields.items()if ev[k]!=v]
            if changed:errors.append([i,t,changed])
            assert y['score']-state[i]['score']==y['reward']
            state[i]=y;hist[i].append((actions[i],y['obs']))
    return errors
def row(key,rec):
    qs=rec['events'];b=rec['first']['score'];assert 0<len(qs)<=50 and all(not x['end']for x in qs[:-1])
    assert len(qs)==50 or qs[-1]['end']
    vals=[b]+[x['score']for x in qs];last=vals[-1];norm=max(0,last)
    assert b+sum(x['reward']for x in qs)==last
    z=[x['rec']for x in qs]
    return dict(family=key[0],case=rec['case'],goal=rec['goal'],initial=b,final=norm,raw=last,delta=norm-b,
         raw_gain=last-b,previous=next(x for x in reversed(vals)if x>=0),solved=int(last==100),failed=int(last<0),
         cap=int(not qs[-1]['end']),actions=len(qs),outside=sum(1-x['canonical']for x in qs),same=sum(x['same']for x in qs),
         repeats=sum(x['cmd']==y['cmd']for x,y in zip(qs,qs[1:])),short=sum(any(e['clip'][k]for k in ('obs','view','inv'))for e in qs),
         tokens=sum(x['tokens']for x in z),padded=sum(x['padded']for x in z),generated=sum(len(x['seq'])for x in z),
         decwidth=sum(x['decwidth']for x in z),**{'at'+str(s):max(0,vals[min(len(qs),s)])for s in [15,30,50]})
def means(table):
    keys=list(table[0])[3:]
    def avg(t,rows):
        return dict(family=t,n=len(rows),**{k:statistics.mean(x[k]for x in rows)for k in keys})
    details=[avg(t,[x for x in table if x['family']==t])for t in sorted(set(x['family']for x in table))]
    assert len(details)==16
    return [avg('macro',details),avg('micro',table),*details]
def run(m,j):
    start=time.monotonic()
    d,doc,keys,tr=locked(m,j)
    traces=[];errors=[]
    with sessions(keys)as w,(d/'games.jsonl').open()as f:
        for off in range(0,len(keys),16):
            block=keys[off:off+16];chunk=[json.loads(next(f))for k in block]
            err=replay(w,tr,block,chunk)
            errors.extend([[i+off,t,k]for i,t,k in err]);traces.extend(chunk)
            print('checked',off,len(traces),len(errors),w.commands,round(time.monotonic()-start,2),flush=True)
        assert not f.read().strip()
    tr.check()
    receipt=dict(model=m,origin=j,job=os.environ['SLURM_JOB_ID'],grader=sha(Path(__file__)),source=sha(d/'complete.json'),
                 original=doc['commands'],commands=w.commands,n=len(keys),errors=errors,vocab=tr.original,time=time.monotonic()-start)
    if errors:
        print('drift',put(BASE/('drift_'+m+'_'+j+'.json'),receipt));raise ValueError(errors[:2])
    assert w.n==len(keys)and w.commands==doc['commands']
    dest=BASE/m;dest.mkdir(exist_ok=False,parents=True)
    table=[row(k,r)for k,r in zip(keys,traces)];totals=means(table)
    report={p:write(dest/p,v)for p,v in [('episodes.csv',table),('summary.csv',totals)]}
    print('done',put(dest/'graded.json',dict(receipt,files=report)))
    print('macro',totals[0])
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

