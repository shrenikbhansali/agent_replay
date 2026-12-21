"""Reconstruct public trajectories from one earlier demonstrator per domain."""
import sqlite3,time,sys,json,os,collections
from trace499 import ROOT,Path,sha,hx,put
PLAN=ROOT/'notes/531_pre.md'
OUT=ROOT/'results/program/531'
def load(p):return json.loads(p.read_text())
def folder(d):return OUT/d
def storage(d):
    if d=='shop':
        import shop525 as s
        sub=s.OUT/'fixed';receipt=sub/'scripts'/'graded.json'
        r=load(receipt);doc=load(sub/'complete.json')
        assert r['receipt']==sha(sub/'complete.json')and doc['pins']==s.proofs()
        assert r['grader']==sha(ROOT/'src/verify525.py')
        assert doc['path']==sha(sub/'paths.jsonl')and r['origin']==doc['job']
        return sub/'paths.jsonl',[receipt,sub/'complete.json',ROOT/'src/shop525.py']
    if d=='home':
        import procedure519 as a
        sub=a.BASE/'fixed';receipt=sub/'both'/'graded.json'
        r=load(receipt);doc=load(sub/'complete.json')
        assert r['manifest']==sha(sub/'complete.json')and doc['pins']==a.hashes()
        assert r['grader']==sha(ROOT/'src/verify519.py')
        assert doc['trace']==sha(sub/'history.jsonl')and r['origin']==doc['job']
        return sub/'history.jsonl',[receipt,sub/'complete.json',ROOT/'src/procedure519.py']
    assert d=='grid'
    import bind515 as b
    sub=b.OUT/'fixed';receipt=sub/'report.json'
    r=load(receipt)
    assert r['pins']==b.commitments515('fixed')and r['trace']==sha(sub/'traces.json')
    return sub/'traces.json',[receipt,ROOT/'src/bind515.py']
def pins(d):
    archive,files=storage(d)
    return {str(k.relative_to(ROOT)):sha(k)for k in [Path(__file__),ROOT/'src/trace499.py',PLAN,archive,*files]}
def record(case,goal,steps,score,win):
    assert len(case)==64 and goal and steps and win in (0,1)and 0<=score<=1
    return dict(case=case,goal=goal,steps=steps,score=score,approved=int(win))
def transition(x,y,action,role,legal):
    assert action and role and isinstance(x,str)
    return dict(obs=x,menu=y,cmd=action,role=role,legal=int(legal))
def grid(path):
    import bind515 as b
    traces=load(path)
    with b.world()as(g,cls):
        assert len(traces)==336
        for (t,s),r in zip(b.cases(g),traces):
            v=b.Game(t,s,g,cls);q=v.env.goal;steps=[];seen=[]
            for row in r['steps']:
                st,msg=v.observe('F');idx,ex=b.bind(q,st,v.cmds,seen)
                cmd=st['menu'][idx];item='move'if cmd in ('turn right','turn left','move forward')else 'object'
                steps.append(transition(st['obs'],st['menu'],cmd,item,idx in st['allowed']))
                v.move(st,idx,None);v.logs[-1]['example']=ex;seen.append(st['obs'])
            a=v.finish()
            assert hx(dict(a,brief=q))==hx(r)
            yield record(hx([t,s]),q,steps,r['score'],r['success'])
def home(path):
    import procedure519 as a
    keys=a.panels()['bank'];assert len(keys)==120
    episodes=[(k,r)for k,m,r in map(json.loads,path.open())if m=='human']
    assert [k for k,r in episodes]==list(map(hx,keys))
    with a.pool(3,keys)as w:
        for j in range(0,len(keys),24):
            batch=keys[j:j+24];rows=episodes[j:j+24]
            g={i:a.Attempt(x,'human')for i,x in w.reset(batch).items()}
            events=[[]for k in batch]
            for t in range(50):
                actions={}
                for i,v in g.items():
                    if v.stop:continue
                    automatic=not v.needs()
                    data=None if automatic else dict(action=a.choose('human',v.event),digest=hx(v.event))
                    text,menu,_=v.state
                    cmd=v.command(data)
                    role=('where'if not automatic else 'access'if cmd.startswith(('go to ','open ','examine '))else 'act')
                    events[i].append(transition(text,menu,cmd,role,cmd in menu));actions[i]=cmd
                if not actions:break
                for i,y in w.step(actions).items():g[i].update(actions[i],y)
            for i,(k,r)in enumerate(rows):
                assert hx(g[i].outcome())==hx(r)
                yield record(k,r['goal'],events[i],r['success'],r['success'])
def shop(path):
    import shop525 as a
    target=a.goals();keys=list(target)
    rows=[(k,r)for k,m,r in map(json.loads,path.open())if m=='LL']
    assert keys==[k for k,r in rows]and len(keys)==384
    with a.shop()as w:
        for j in range(0,len(rows),48):
            batch=rows[j:j+48]
            env=w.start([k for k,r in batch]);events=[[]for _ in env]
            vs=[a.Trial(target[k],x,'LL')for (k,r),x in zip(batch,env)]
            for t in range(a.CAP):
                actions={}
                for i,g in enumerate(vs):
                    if g.stop:continue
                    role='query'if t==0 else 'submit'
                    if g.next['kind']=='select':
                        event=g.next['content'];role=event['task']
                        g.advance(a.deterministic(event,'L'))
                    cmd=g.next['text'];assert cmd==batch[i][1]['actions'][t][0]
                    text,menu=g.view[:2]
                    valid=menu['has_search_bar']if t==0 else (cmd[6:-1]in menu['clickables'])
                    events[i].append(transition(text,menu,cmd,role,valid))
                    actions[i]=cmd
                if not actions:break
                for i,y in w.step(actions).items():vs[i].step(y)
            for g,(k,r),steps in zip(vs,batch,events):
                assert hx(g.finish())==hx(r)
                yield record(hx(k),g.goal,steps,r['reward'],r['exact'])
            print('verified',j,len(batch),flush=True)
def stats(rows):
    out={}
    for tag,block in [('all',rows),('success',[x for x in rows if x['approved']])]:
        steps=[e for g in block for e in g['steps']]
        out[tag]=dict(n=len(block),goals=len(set(g['goal']for g in block)),steps=len(steps),
           roles=dict(collections.Counter(e['role']for e in steps)),invalid=sum(1-e['legal']for e in steps),
           words=sum(len(x['cmd'].split())for x in steps))
    return out
def read(d):
    dest=folder(d);doc=load(dest/'verified.json')
    assert pins(d)==doc['pins'] and doc['file']==sha(dest/'public.jsonl')
    rows=list(map(json.loads,(dest/'public.jsonl').open()))
    assert doc['stats']==stats(rows)and doc['order']==hx([x['case']for x in rows])
    return rows
def execute(d):
    start=time.monotonic();p=pins(d);src,_=storage(d)
    rows=list({'grid':grid,'home':home,'shop':shop}[d](src))
    keys=[r['case']for r in rows];assert len(keys)==len(set(keys))
    assert sum(x['approved']for x in rows)==dict(shop=153,home=119,grid=212)[d]
    dest=folder(d);dest.mkdir(parents=True,exist_ok=False)
    stat=stats(rows);print(stat)
    with (dest/'public.jsonl').open('x')as f:
        for row in rows:print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f)
    print('done',put(dest/'verified.json',dict(stats=stat,order=hx(keys),pins=p,file=sha(dest/'public.jsonl'),
          job=os.environ['SLURM_JOB_ID'],seconds=time.monotonic()-start)))
    assert hx(read(d))==hx(rows)
if __name__=='__main__':
    os.umask(0o077);execute(*sys.argv[1:])

