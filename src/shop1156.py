"""Public-information product choice before and after preview, verified via WebShop."""
import sqlite3,json,os,sys,statistics,time
import shop525 as w
from trace499 import hx,sha,ROOT,Path,put
OUT=ROOT/'results/program/1156'
def split(group):
    assert group in ('bank','probe','development')
    return dict(list(w.goals(group).items())[:384])
def pins():
    return {**w.proofs(),**{str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__).resolve(),ROOT/'notes/1156_pre.md']}}
def observe(views,commands):
    products=w.products(*views[1][:2])
    assert products
    backed=[hx(views[j])==hx(views[1]) for j in (3,5,7)]
    previews=[]
    for j in (2,4,6):
        assert commands[j]=='click[< prev]'
        key=commands[j-1][6:-1]
        options,_=w.option_sets(*views[j][:2])
        previews.append(dict(key=key,options=options))
    assert len(set(p['key']for p in previews))==3
    return products,previews,all(backed)
def scripted(env,goals,method):
    front=env.start(list(goals));games=[w.Trial(q,y,method)for y,q in zip(front,goals.values(),strict=True)]
    state=[[y]for y in front]
    for j in range(w.CAP):
        acts={}
        for i,g in enumerate(games):
            if g.stop:continue
            if g.next['kind']=='select':
                g.advance(w.deterministic(g.next['content'],g.next['method']))
            acts[i]=g.next['text']
        if not acts:break
        for i,y in env.step(acts).items():
            state[i].append(y);games[i].step(y)
    return [(g.finish(),views)for g,views in zip(games,state)]
def replay(env,rows):
    if not rows:return
    init=env.start([r['id']for r in rows])
    suffix=[[g['cmds'][0]]+g['cmds'][7:]for g in rows]
    ok=[hx(x)==g['states'][0] for x,g in zip(init,rows)]
    for j in range(max(map(len,suffix))):
        actions={i:cmds[j]for i,cmds in enumerate(suffix)if j<len(cmds)}
        for i,y in env.step(actions).items():
            r=rows[i]
            ok[i]&=hx(y)==r['states'][1 if j==0 else j+7]
            if j+1==len(suffix[i]):
                r['short_reward']=y[2]
                r['same']=bool(ok[i]and y[-1]and y[2]==r['reward'])
def collect(env,goals):
    xl=scripted(env,goals,'XL');ll=scripted(env,goals,'LL')
    rows=[]
    for (k,q),(g,views),(base,short)in zip(goals.items(),xl,ll,strict=True):
        cmds=[t[0]for t in g['actions']]
        assert g['reason']==base['reason']=='submitted'
        assert hx(views[1])==hx(short[1])
        items,previews,back=observe(views,cmds)
        assert cmds[7]in [w.click(p['key'])for p in items]
        rows.append(dict(id=k,goal=q,items=items,previews=previews,back=back,
              target=cmds[7],cmds=cmds,states=[hx(x)for x in views],reward=g['reward'],
              lexical=base['reward'],lex_cmds=[t[0]for t in base['actions']],same=False))
    replay(env,[r for r in rows if r['reward']==1 and r['back']])
    return rows
def metrics(rows):
    return dict(n=len(rows),exact=sum(g['reward']==1 for g in rows),lexical=sum(g['lexical']==1 for g in rows),
        wins=sum(g['reward']==1 and g['lexical']!=1 for g in rows),
        losses=sum(g['reward']!=1 and g['lexical']==1 for g in rows),
        average=statistics.mean(g['reward']for g in rows),baseline=statistics.mean(g['lexical']for g in rows),
        unchanged=sum(g['back']for g in rows),common=sum(g['same']for g in rows))
def main(group,job,check=False):
    p=OUT/group/job;start=time.monotonic();goals=split(group)
    if not check:p.mkdir(parents=True)
    traces=p/'traces.jsonl';allrows=[]
    if check:
        prev=json.loads((p/'complete.json').read_text())
        assert sha(traces)==prev['digest'] and prev['pins']==pins()
        expected=[json.loads(x)for x in traces.read_text().splitlines()]
        assert len(expected)==len(goals)
    with w.shop()as env,traces.open('r'if check else 'x')as f:
        for t in range(0,len(goals),48):
            part=collect(env,dict(list(goals.items())[t:t+48]))
            if check:assert part==expected[t:t+48]
            else:
                for rec in part:print(json.dumps(rec,separators=(',',':')),file=f)
                f.flush()
            allrows.extend(part);print(group,metrics(allrows),round(time.monotonic()-start,1))
    result=dict(group=group,job=job,stats=metrics(allrows),pins=pins(),digest=sha(traces),env=env.summary)
    if check:
        assert result==prev
        put(p/'checked.json',dict(result,verifier=os.environ['SLURM_JOB_ID']))
    else:put(p/'complete.json',result)
if __name__=='__main__':
    main(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else os.environ['SLURM_JOB_ID'],len(sys.argv)>2)
