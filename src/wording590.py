"""Match native grammar changes to substitutions in the public mission text on training games."""
import sqlite3,sys,os,collections,time,contextlib,functools,zipfile
import descriptions589 as lessons
from descriptions589 import ROOT,Path,sha,hx,put,load,json,source,home,policy,PREFIX
OUT=ROOT/'results/program/590'
LOCK=OUT/'verified.json'
def pins():
    return dict(origin=lessons.pins(),env=home.pins(),files={p.name:sha(p)for p in (
        lessons.DOC,lessons.LOCK,Path(__file__),Path(lessons.__file__),Path(policy.__file__))})
def replace(game,target):
    grammar=game['grammar']
    q,a,b=lessons.grammar(grammar)
    assert target and target==target.strip() and not any(v in target for v in ('#','{','}','[',']','\\','\r','\n',PREFIX,'"""'))
    part=json.dumps([{'rhs':PREFIX+target}],ensure_ascii=False)
    candidate=grammar[:a]+part+grammar[b:]
    assert lessons.grammar(candidate)[0]==target
    return dict(game,grammar=candidate)
def worker(goals,*args):
    base=home.data
    def altered(z,k):
        row=base(z,k)
        return replace(row,goals[k])
    home.data=altered
    try:home.child(*args)
    finally:home.data=base
@contextlib.contextmanager
def native(goals):
    original=home.child
    home.child=functools.partial(worker,goals)
    try:
        with home.pool(3,list(goals))as actors:
            home.child=original
            yield actors
    finally:home.child=original
def amended(obs,expected,target):
    assert obs.count(PREFIX)==1 and policy.mission(obs)==expected
    before,tail=obs.split(PREFIX)
    # Match the template's surrounding whitespace. Never render both goals.
    x=before+PREFIX+tail.replace(expected,target,1)
    assert policy.mission(x)==target
    return x
def common(entry,goal):
    obs,opts,end=entry
    assert policy.mission(obs)==goal
    return [obs.partition(PREFIX)[0],opts,end]
def sequence(backend,keys,goal,template,old=None):
    info={}
    for t in range(0,len(keys),24):
        block=keys[t:t+24]
        start=backend.reset(block)
        assert set(start)==set(range(len(block)))
        for i,(obs,menu,end)in start.items():
            k=block[i]
            assert not end and menu and menu==sorted(set(menu))
            assert policy.mission(obs)==(goal[k] if old else template[k])
            if old:assert hx(obs)==old[k]['intro']
            else:obs=amended(obs,template[k],goal[k])
            info[k]=dict(intro=hx(obs),initial=hx(common((obs,menu,end),goal[k])),log=[])
        state=start
        for j in range(4):
            commands={}
            for i,(obs,choices,end)in state.items():
                if end:continue
                # Action choices are independent of all target names and earlier score.
                commands[i]=min(choices,key=lambda s:hx([10590,j,s]))
            if not commands:break
            state=backend.step(commands)
            for i,(obs,menu,end)in state.items():
                k=block[i]
                assert PREFIX not in obs and template[k]not in obs and goal[k]not in obs
                info[k]['log'].append([hx(commands[i]),hx([obs,menu,end])])
        if old:
            for k in block:assert info[k]==old[k],hx(k)
        if t%120==0:print('verified'if old else'checked',t+len(block),len(keys),flush=True)
    return info
def safe():
    z=load(LOCK)
    assert z['pins']==pins()and z['data']==sha(OUT/'traces.json')and z['n']==1056
    return lessons.verified()
def run():
    sig=pins();cohorts,desc=lessons.verified()
    start=time.monotonic();logs={};total=0;count=0
    assert not desc=={}and not any(lessons.PREFIX in s for z in desc.values()for s in z['annotations'])
    for j in range(3):
        keys=sum(cohorts.values(),[])if j==0 else cohorts['probe']
        if j==0:assert len(keys)==816
        else:assert len(keys)==120
        template={k:desc[hx(k)]['template'] for k in keys}
        roles={k:lessons.human(desc[hx(k)],j)for k in keys}
        with home.pool(3,keys)as source_env:
            plain=sequence(source_env,keys,roles,template)
        with native(roles)as changed:
            native_results=sequence(changed,keys,roles,template,plain)
        assert native_results==plain
        logs[str(j)]={hx(k):v for k,v in plain.items()}
        total+=sum(len(v['log'])for v in plain.values())
        count+=len(keys)
        print('roundtrip',j,count,total,round(time.monotonic()-start,2),flush=True)
    assert count==1056 and sig==pins()
    print('done',put(LOCK,dict(job=os.environ['SLURM_JOB_ID'],pins=sig,data=put(OUT/'traces.json',logs),
               n=count,commands=total,seconds=time.monotonic()-start)))
    assert safe()==(cohorts,desc)
if __name__=='__main__':
    os.umask(0o077);run()
