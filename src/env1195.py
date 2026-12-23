"""Free-text ScienceWorld batches. The actor gets exactly the mission, view, inventory and feedback."""
import sqlite3,os,sys,re,time,tempfile,json,collections,gzip
from pathlib import Path
from bxproof import freeze,load,sha
import helpmem1195 as mem
from helpmem1195 import ROOT,hx,put,sw,OUT
WIDTH=12
def pins():
    return dict(mem.pins(),**{str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))})
def action(text):
    first=(text.strip().splitlines()or[''])[0].lower()
    cmd=re.sub(r'^(?:next )?(?:action|command)\s*:\s*','',first.strip(' >*' + chr(96)))
    cmd=' '.join(cmd.strip(" \t>\"'*.:"+chr(96)).split())
    if not cmd or len(cmd)>250 or any(ord(x)<32 for x in cmd):return 'invalid command'
    if cmd.startswith(('reset','teleport','debug','quit','restart','exit','load ','save ','get gold','gold ')):
        return 'invalid command'
    return cmd
def publiclink(y):
    return dict(visible=hx(mem.public(y)),end=y['end'],score=y['score'],reward=y['reward'],moves=y['moves'])
def load_group(worker,pairs,scope):
    pool,worlds=worker
    work={i:pool.submit(sw.reset,worlds[i],t,v,scope)for i,(t,v)in enumerate(pairs)}
    return {i:f.result()for i,f in work.items()}
def advance(worker,actions):
    pool,worlds=worker
    work={i:pool.submit(sw.s.turn,worlds[i],a)for i,a in actions.items()}
    return {i:f.result()for i,f in work.items()}
def batch(worker,pairs,scope,helper,decide=None,expected=None):
    start=load_group(worker,pairs,scope)
    hist={i:[]for i in start}
    rows=[dict(key=hx(pair),task=pair[0],goal=hx(start[i][0]),initial=publiclink(start[i][1]),events=[])
                       for i,pair in enumerate(pairs)]
    states={i:y for i,(_,y)in start.items()};tasks={i:q for i,(q,y)in start.items()}
    for step in range(sw.CAP):
        current={i:mem.public(y)for i,y in states.items()if not y['end']}
        if not current:break
        visible={i:(tasks[i],y,hist[i],helper.suggest(tasks[i],y,hist[i]))for i,y in current.items()}
        if decide is None:
            choices={i:dict(cmd=action(x[-1]))for i,x in visible.items()}
        else:
            prior={i:expected[i]['events'][step]for i in visible}if expected is not None else None
            choices=decide(visible,prior)
        assert set(visible)==set(choices)
        after=advance(worker,{i:z['cmd']for i,z in choices.items()})
        for i,y in after.items():
            cmd=choices[i]['cmd'];advice=visible[i][-1]
            event=dict(choices[i],suggestion=hx(advice),agree=int(cmd==action(advice)),
                     listed=int(cmd in states[i]['menu']),same=int(mem.public(y)==current[i]),**publiclink(y))
            rows[i]['events'].append(event)
            if expected is not None:assert event==expected[i]['events'][step],(i,step,hx(event))
            hist[i].append((cmd,y['obs']));states[i]=y
    assert all(y['end']or len(r['events'])==sw.CAP for y,r in zip(states.values(),rows,strict=True))
    if expected is not None:assert rows==expected
    return rows
COLS=('score','success','signed','reset','prior','actions','failed','limit','at15','at30','agree','unchanged',
      'not_listed','repeats','inp','out')
def scores(row):
    ev=row['events']
    assert len(ev)<=sw.CAP
    points=[v['score']for v in [row['initial'],*ev]]
    last=ev[-1]if ev else row['initial']
    score=points[-1]
    prior=next((v for v in points[::-1]if v>=0),0)
    at=lambda n:max(points[min(n,len(ev))],0)
    return [max(score,0),int(score==100),score,points[0],prior,len(ev),int(score<0),int(not last['end']),at(15),at(30),
            sum(x['agree']for x in ev),sum(x['same']for x in ev),sum(1-x['listed']for x in ev),
            sum(a['cmd']==b['cmd']for a,b in zip(ev,ev[1:])),sum(x.get('inp',0)for x in ev),sum(len(x.get('ids',[]))for x in ev)]
def metrics(rows):
    num=collections.Counter();by=collections.defaultdict(list)
    for r in rows:
        vals=scores(r);num.update(dict(zip(COLS,vals,strict=True)));by[r['task']].append(vals)
    macro={k:sum(sum(v[j]for v in rs)/len(rs)for rs in by.values())/len(by)for j,k in enumerate(COLS)}
    return dict(n=len(rows),types=len(by),totals=dict(num),macro=macro)
def read(path):
    with gzip.open(path,'rt')as f:return [json.loads(line)for line in f]
def play(node,worker,helper,name,decide=None,check=False):
    pairs=sw.split()[0]['probe'];scope=set(pairs)
    dest=node/(name+'.jsonl.gz')
    previous=read(dest)if check else None
    results=[];start=time.monotonic()
    with gzip.open(dest,'rt'if check else'xt',compresslevel=3)as f:
        for j in range(0,len(pairs),WIDTH):
            rows=batch(worker,pairs[j:j+WIDTH],scope,helper,decide,previous[j:j+WIDTH]if check else None)
            if not check:
                for row in rows:print(json.dumps(row,separators=(',',':')),file=f)
                f.flush()
            results.extend(rows)
            sc=metrics(results)
            print(name,sc['n'],round(sc['macro']['score'],2),sc['totals']['success'],
                     sc['totals']['actions'],round(time.monotonic()-start,1),flush=True)
    assert len(results)==len(pairs)==165 and sc['types']==30
    if check:assert previous==results
    return sc
def direct(job,check=False):
    node=OUT/job
    source=pins();bank=mem.source()
    if not check:node.mkdir(parents=True)
    else:
        old=load(node/'complete.json')
        assert sha(node/'direct.jsonl.gz')==old['trace']and old['sources']==source
    with sw.clients(WIDTH)as worker:scores=play(node,worker,mem.Memory(bank),'direct',check=check)
    assert source==pins()
    info=dict(job=job,sources=source,metrics=scores,trace=sha(node/'direct.jsonl.gz'))
    if check:
        assert job!=os.environ['SLURM_JOB_ID']and info==old
        freeze(node/'checked.json',dict(info,receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='run':direct(os.environ['SLURM_JOB_ID'])
    elif sys.argv[1]=='check':direct(sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
