"""ALFWorld counterfactual reset diagnostics on bootstrap training rooms."""
from boot435 import inputs,reset,play,bootstrap,prior,Task,ROOT,CAP,SEED,ghash,sha,write,VAULT,INDEX
from lesson_native import execute
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,os,time
def digest(z):
    return ghash(json.dumps(z,sort_keys=True,ensure_ascii=False,separators=(',',':')))
def attempt(world,initial,limit,order):
    st=execute(world,initial,OLD,SEED,limit,order)
    return [world.log,st]
def bounded_call(world,cmd,now,deadline):
    if now()>=deadline:raise TimeoutError
    return world.step(cmd)
def one(a):
    u,path,d,initial=a
    rec={};public={}
    for v in ('normal','reverse','one','invalid'):
        limit=1 if v in ('one','invalid') else CAP
        order=list(reversed(range(len(Task.parse(initial).places))))if v=='reverse'else None
        def run():
            world=reset(path,d,initial)
            if v=='invalid':
                msg=world.step('go to imaginarydesk 9999')
                assert not world.done
                return [world.log,dict(commands=1,win=False,result='invalid',nothing=msg=='Nothing happens.')]
            return attempt(world,initial,limit,order)
        x=run();y=run()
        log,st=x
        assert len(log)==st['commands']<=limit
        r=reset(path,d,initial)
        try:bounded_call(r,'look',lambda:1,1)
        except TimeoutError:assert not r.done and not r.log
        else:raise ValueError('clock')
        for command,_,_ in log:
            if r.done:break
            r.step(command)
        if r.done:
            try:r.step('look')
            except AssertionError:pass
            else:raise ValueError('terminal accepted a command')
        hp=lambda l:digest([initial,l])
        public[v]=dict(same=digest(x)==digest(y),trace=hp(log)==hp(r.log),initial=ghash(initial),
           result=st['result'],end=st['win']==r.done,rounds=len(log),actions=hp([a for a,b,c in log]),
           obs=digest([b for a,b,c in log]),sequence=hp(log),again=hp(y[0]),replayed=hp(r.log),
           **({'nothing':st['nothing']} if v=='invalid' else {}))
        if v=='normal':
            public[v]['archive']=st['win']==(u in WINS) and (u not in WINS or
                digest([WINS[u]['log'],WINS[u]['status']])==digest(x))
        rec[v]=[x,y,r.log]
    return u,rec,public
def run():
    global OLD,WINS
    os.umask(0o077)
    OLD=prior('olmo7');q,WINS=bootstrap()
    ids=sorted(q['boot'],key=lambda u:ghash('463|'+u))[:36]
    tally=Counter();public={};private={}
    with ProcessPoolExecutor(max_workers=int(os.environ['SLURM_CPUS_PER_TASK']))as ex:
        for u,rec,pub in ex.map(one,inputs(q,ids)):
            public[u]=pub;private[u]=rec
            for v,x in pub.items():
                tally[v+'_'+x['result']]+=1
                for check in ('same','trace','end','archive','nothing'):
                    if check in x:tally[check+'_ok' if x[check] else check+'_fail']+=1
    assert set(public)==set(ids)
    tag=os.environ['SLURM_JOB_ID']
    key=write(VAULT/('reset463_'+tag+'.json'),private)
    source=[Path(__file__),INDEX,ROOT/'notes/463_pre.md',ROOT/'src/boot435.py',ROOT/'src/skill_rooms.py',ROOT/'src/lesson_native.py']
    print(tally)
    print('saved',write(ROOT/'results/program/463'/(tag+'.json'),dict(pins={p.name:sha(p)for p in source},
      private=key,job=tag,results=public,total=tally)))
    for k in ('same','trace','end','archive','nothing'):assert not tally[k+'_fail']
if __name__=='__main__':run()
