"""Matched ALFWorld collections, with and without a location memory from successful searches."""
import sqlite3,sys,os,re,collections,json,statistics
import procedure519 as h
from trace499 import hx,sha,ROOT,Path,put
OUT=ROOT/'results/program/1153'
BANK=h.BASE/'fixed/history.jsonl'
MODES=('hash','memory','human')
def sample():
    p=h.panels()
    avoid={Path(k).parent.parent for k in p['bank']+p['probe']}
    by=collections.defaultdict(list)
    for k in sorted(p['development'],key=lambda k:hx([1153,k])):
        if Path(k).parent.parent not in avoid:by[h.parts(k)[0]].append(k)
    assert len(by)==6
    keys=[by[t][i]for i in range(40)for t in sorted(by)]
    assert len(set(keys))==240
    return keys
def prior():
    assert sha(BANK)==json.loads((BANK.parent/'complete.json').read_text())['trace']
    counts=collections.Counter(); allplaces=collections.Counter(); seen=set()
    for line in BANK.read_text().splitlines():
        key,kind,g=json.loads(line)
        if kind!='hash' or not g['success']:continue
        assert key not in seen
        seen.add(key)
        for cmd,*_ in g['moves']:
            pair=re.fullmatch(r'take (\w+) \d+ from (\w+) \d+',cmd)
            if pair:
                counts[pair.groups()]+=1;allplaces[pair[2]]+=1
    assert len(seen)==112 and sum(allplaces.values())>=112
    return counts,allplaces
def select(mode,event,table):
    if mode!='memory':return h.choose(mode,event)
    local,global_=table
    return min(event['options'],key=lambda x:(-local[event['item'],h.noun(x)],-global_[h.noun(x)],hx(['519',event['goal'],event['item'],x])))
def stats(rows):
    return dict(n=len(rows),wins={str(t):sum(g['win'] and len(g['steps'])<=t for g in rows)for t in [10,15,30,50]},
                cost=statistics.mean(len(g['steps'])if g['win']else 50 for g in rows),
                decisions=sum(len(g['steps'])for g in rows if g['win']),
                illegal=sum(s['cmd']not in s['menu']for g in rows for s in g['steps']))
def play(env,keys,mode,table):
    games={i:h.Attempt(y,'hash')for i,y in env.reset(keys).items()}
    traces=[[]for g in games]
    for turn in range(50):
        actions={}
        for i,g in games.items():
            if g.stop:continue
            obs,menu,_=g.state
            search=g.needs()
            cmd=g.command(dict(action=select(mode,g.event,table)) if search else None)
            traces[i].append(dict(obs=obs,menu=menu,cmd=cmd,search=search,phase=g.event['phase']))
            actions[i]=cmd
        if not actions:break
        for i,y in env.step(actions).items():games[i].update(actions[i],y)
    return [dict(key=hx(k),family=h.parts(k)[0],room=h.parts(k)[1],steps=traces[i],win=bool(g.state[-1]),
                 stop=g.stop,terminal=hx(g.state))for (i,g),k in zip(games.items(),keys)]
def pins():
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__).resolve(),ROOT/'notes/1153_pre.md',BANK,Path(h.__file__),h.FILE,h.PROOF]}
def collect(mode,job):
    assert mode in MODES
    rows=[];keys=sample();table=prior()
    path=OUT/mode/job;path.mkdir(parents=True)
    with h.pool(3,keys)as env,(path/'trace.jsonl').open('x')as f:
        for j in range(0,len(keys),24):
            batch=play(env,keys[j:j+24],mode,table)
            for row in batch:print(json.dumps(row,separators=(',',':')),file=f)
            f.flush();rows.extend(batch);print(mode,j,stats(rows))
    put(path/'complete.json',dict(pins=pins(),job=job,mode=mode,trace=sha(path/'trace.jsonl'),stats=stats(rows)))
def read(mode,job):
    path=OUT/mode/job
    report=json.loads((path/'complete.json').read_text())
    rows=[json.loads(x)for x in(path/'trace.jsonl').read_text().splitlines()]
    assert report==dict(pins=pins(),job=job,mode=mode,trace=sha(path/'trace.jsonl'),stats=stats(rows))
    return rows
def check(jobs):
    keys=sample();table=prior();runs={}
    assert len(jobs)==len(MODES)
    with h.pool(3,keys)as env:
        for mode,job in zip(MODES,jobs):
            rows=runs[mode]=read(mode,job)
            assert len(rows)==len(keys)
            for j in range(0,len(keys),24):
                part=rows[j:j+24];state=env.reset(keys[j:j+24])
                trials={i:h.Attempt(y,'hash')for i,y in state.items()}
                for t in range(50):
                    acts={}
                    for i,g in trials.items():
                        if g.stop:continue
                        step=part[i]['steps'][t]
                        assert hx(g.state)==hx([step['obs'],step['menu'],False])
                        assert step['search']==g.needs()
                        cmd=g.command(dict(action=select(mode,g.event,table)) if g.needs() else None)
                        assert step['cmd']==cmd and step['phase']==g.event['phase']
                        acts[i]=cmd
                    if not acts:break
                    for i,y in env.step(acts).items():trials[i].update(acts[i],y)
                for i,g in trials.items():
                    r=part[i];k=keys[j+i]
                    assert (r['key'],r['family'],r['room'])==(hx(k),*h.parts(k))
                    assert r['win']==g.state[-1] and r['stop']==g.stop and r['terminal']==hx(g.state)
                    assert len(r['steps'])==len(g.moves)
            print(mode,stats(rows))
    common=[j for j in range(len(keys)) if all(r[j]['win']for r in runs.values())]
    summary={m:dict(all=stats(v),common=stats([v[j]for j in common]))for m,v in runs.items()}
    print(summary)
    put(OUT/'checked.json',dict(pins=pins(),jobs=dict(zip(MODES,jobs)),job=os.environ['SLURM_JOB_ID'],common=common,stats=summary,
        traces={m:sha(OUT/m/j/'trace.jsonl')for m,j in zip(MODES,jobs)}))
if __name__=='__main__':
    if sys.argv[1]=='check':check(sys.argv[2:])
    else:collect(sys.argv[1],os.environ['SLURM_JOB_ID'])
