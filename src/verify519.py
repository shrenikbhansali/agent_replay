"""Validate the native command trace and all reader inputs before computing the development score."""
from home519 import *
from procedure519 import choose
import csv,collections,statistics,contextlib
def load(p):return json.loads(p.read_text())
def origin(m,v,j):
    if m=='fixed':
        assert v=='both'
        return BASE/'fixed'
    return ROOT/'runs'/(name(m,v)+'_'+j)
def validate(m,v,j,keys):
    d=origin(m,v,j);doc=load(d/'complete.json')
    assert doc['pins']==hashes() and doc['groups']==hx(keys) and doc['job']==j
    assert sha(d/'history.jsonl')==doc['trace'] and doc['n']==(2 if m=='fixed'else 1)*len(keys)
    if m=='fixed':return d,doc,None
    from transformers import AutoTokenizer
    assert m==doc['model']and v==doc['mode']
    assert load(d/'args.json')==dict(m=m,mode=v,tag='bank',seed=10519,lr=.00005)
    assert load(d/'hashes.json')=={k.name:sha(k)for k in scripts()}
    assert all(sha(d/'code'/f.name)==sha(f)for f in scripts())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{m}.json')and env['rank']==8 and env['seed']==10519
    assert env['target']=='full'and env['choices']==choices(m)and env['ids']==ALPHA['ids'][m]
    tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
    return d,doc,tr
def replay(cluster,batch,mode,rows,tr):
    stats=collections.Counter();texts=[];lengths=[]
    sessions={i:Attempt(y,mode)for i,y in cluster.reset(batch).items()}
    for t in range(LIMIT):
        inp={}
        for i,g in sessions.items():
            if g.stop:continue
            r=rows[i];data=None
            if g.needs():
                if tr is None:data=dict(action=choose(mode,g.event),digest=hx(g.event))
                else:
                    p,text=query(g)
                    stored=r['decisions'][len(g.decisions)]
                    rec=stored['rec']
                    assert 0<rec['tokens']<=rec['padded']<=3500
                    data=answer(p,rec)
                    texts.append(render(tr,text));lengths.append(rec['tokens'])
                    stats.update(calls=1,tokens=rec['tokens'],padded=rec['padded'],size=len(p['options']),excluded=len(p['options'])-len(p['legal']))
            inp[i]=g.command(data)
            assert inp[i]==r['moves'][t][0]
        if not inp:break
        for i,step in cluster.step(inp).items():
            g=sessions[i];g.update(inp[i],step)
            assert hx(g.moves[-1])==hx(rows[i]['moves'][t])
        if len(texts)>200:
            assert list(map(len,tr(texts,add_special_tokens=False,return_attention_mask=False).input_ids))==lengths
            texts.clear();lengths.clear()
    if texts:assert list(map(len,tr(texts,add_special_tokens=False,return_attention_mask=False).input_ids))==lengths
    assert all(hx(g.outcome())==hx(r)for g,r in zip(sessions.values(),rows))
    return stats
def metrics(key,e,mode):
    win=e['success'];n=len(e['moves'])
    assert 0<=n<=50 and (not win or n>0)
    allreads=[v['rec']for v in e['decisions']if 'rec'in v]
    t,room=parts(key)
    return dict(mode=mode,case=hx(key),family=t,room=room,goal=hx(e['goal']),stop=e['reason'],success=win,actual=n,charged=n if win else LIMIT,
        area=win*(51-n)/50,invalid=sum(not v[2]for v in e['moves']),nothing=sum(v[3].startswith('Nothing happens.')for v in e['moves']),
        calls=len(allreads),decisions=len(e['decisions']),tokens=sum(x['tokens']for x in allreads),padded=sum(x['padded']for x in allreads),
        **{'at'+str(h):int(win and n<=h)for h in (5,10,15,20,30,50)})
def summarize(rows):
    tags=sorted(set(r['family']for r in rows));conditions=list(dict.fromkeys(r['mode']for r in rows))
    fields=list(rows[0])[list(rows[0]).index('success'):]
    stats=[]
    for a in conditions:
        for t in ['all',*tags]:
            batch=[x for x in rows if x['mode']==a and (t=='all'or t==x['family'])]
            wins=[x for x in batch if x['success']]
            u={f:statistics.mean(x[f]for x in batch)for f in fields}
            assert abs(u['area']-(51*u['success']-sum(x['actual']for x in wins)/len(batch))/50)<1e-9
            stats.append(dict(mode=a,family=t,n=len(batch),wins=len(wins),rooms=len(set(v['room']for v in batch)),
                unique=len(set(v['goal']for v in wins)),**u))
    return stats
def write(p,table):
    with p.open('x')as f:
        out=csv.DictWriter(f,fieldnames=list(table[0]));out.writeheader();out.writerows(table)
    return sha(p)
def audit(m,v,j):
    keys=panels()['bank']
    tic=time.monotonic();d,doc,tr=validate(m,v,j,keys)
    modes=['hash','human']if m=='fixed'else[v]
    details=[];marks=collections.Counter()
    with pool(3,keys)as c,(d/'history.jsonl').open()as f:
        for mode in modes:
            for offset in range(0,len(keys),24):
                batch=keys[offset:offset+24];items=[]
                for k in batch:
                    h,w,e=json.loads(next(f));assert (h,w)==(hx(k),mode);items.append(e)
                marks+=replay(c,batch,mode,items,tr)
                details.extend(metrics(k,e,mode)for k,e in zip(batch,items))
                print('verified',mode,offset,round(time.monotonic()-tic,2),flush=True)
        assert not f.read().strip()
    if tr is not None:
        token=tr.encode(render(tr,'Choose a command.'),add_special_tokens=False)
        assert doc['counts']['eval']==marks['tokens']+len(token)
        assert doc['counts']['eval_padded']==marks['padded']+((len(token)+7)//8)*8
        assert doc['counts']['steps']==doc['counts']['train']==0
    dest=BASE/m/v;dest.mkdir(parents=True,exist_ok=False)
    totals=summarize(details)
    files={q:write(dest/q,tab)for q,tab in [('episodes.csv',details),('summary.csv',totals)]}
    report=dict(model=m,mode=v,job=os.environ['SLURM_JOB_ID'],origin=j,grader=sha(Path(__file__)),
           manifest=sha(d/'complete.json'),files=files,actions=marks,checks=len(details),workers=c.stats,wall=time.monotonic()-tic)
    print(put(dest/'graded.json',report))
    for x in totals:
        if x['family']=='all':print('total',x,flush=True)
if __name__=='__main__':
    os.umask(0o077);audit(*sys.argv[1:])
