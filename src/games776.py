"""Enroll disjoint generated BabyAI layouts and reproduce the two public training histories."""
import sqlite3,sys,os,collections,time,itertools,contextlib,io,functools
import lesson582 as prior
from lesson582 import ROOT,Path,sha,hx,put,load,board,frame,grid,core,deploy,panel,t,json,interface,flow,c
OUT=ROOT/'results/program/776'
DOC=ROOT/'notes/776_pre.md'
LOCK=OUT/'certified.json'
PROMPTS=OUT/'layouts.json'
HISTORY=OUT/'teaching.json'
TEACH=tuple(range(31000,31032))
SERVE=tuple(range(32000,32032))
T=board.OUT/'T'
board.parser.prepare()
def pins():
    files=[DOC,Path(__file__),Path(prior.__file__),Path(frame.__file__),Path(board.__file__),Path(interface.__file__),
           T/'verified.json',T/'played.json',ROOT/'src/record531.py',ROOT/'src/collect548.py',frame.ENROLL]
    return dict(files={str(k.resolve().relative_to(ROOT)):sha(k)for k in files},interface=board.pins())
def lists(doc,guard):
    def extract(name):
        keys=[k for u in frame.BUNDLES for k in frame.stream(doc,u,name)]
        levels=list(dict.fromkeys(t for t,s in keys))
        assert len(keys)==len(set(keys))and set(keys)==set(itertools.product(levels,TEACH))
        return levels
    a,b=extract('source'),extract('target')
    assert len(a)==len(b)==7 and set(a).isdisjoint(b)
    x=sorted(set(guard['seeds'])-set(a+b))
    assert len(x)==14
    conventional=extract('conventional')
    assert len(conventional)==10
    return dict(earlier=a,incoming=b,untrained=x,conventional=conventional)
class Board(board.Board):
    """Extend the approved development-seed check. All action accounting remains inherited."""
    def __init__(self,key,guard,cls,verified=False):
        level,seed=key
        grid.check(guard,'baby',level,seed)
        assert seed in TEACH+SERVE
        self.key=key;self.hash=hx(key)
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            self.w=w=cls(game_name=level,seed=seed,need_render=False)
        self.goal=str(w.env.unwrapped.mission)
        self.wrapper=str(w.goal)
        self.view=w._get_obs();self.last=self.view
        self.done=self.terminal=self.truncated=False
        self.reward=0.;self.calls=0;self.native=0;self.valid=0;self.queries=0
        self.wrapper_done=False
        self.log=[];self.silent=0;self.aborted=0
        self.checked=verified
        self._step=w.env.step;w.env.step=self.observe
        self._verify=w.verify_action;w.verify_action=self.verify
        self.response=[]
def teacher(key,guard,cls,doc,reference):
    b=Board(key,guard,cls,True);board.authorize(b,doc)
    steps=[];past=[]
    try:
        for k in range(25):
            obs,menu=b.panel()
            cmd=board.simple(b.goal,obs,menu,past,'T')
            assert cmd in c.menus('grid',b.goal,obs,menu,past)
            steps.append(dict(obs=obs,menu=menu,cmd=cmd,legal=1,role='external'))
            b.command(cmd)
            past.append(dict(obs=obs,menu=menu,cmd=cmd))
            if b.done:break
        stats=b.finish()
        assert dict(stats,commands=[z['cmd']for z in steps])==reference
        return dict(case=b.hash,goal=b.goal,steps=steps,score=stats['reward'],approved=stats['win']),stats
    finally:b.close()
def read():
    o=load(LOCK)
    assert o['pins']==pins()and o['teaching']==sha(HISTORY)and o['entries']==sha(PROMPTS)
    return load(HISTORY),load(PROMPTS),o
def entries(groups):
    return [(lev,seed)for seed in SERVE for group in ('earlier','incoming','untrained')for lev in groups[group]]
def run():
    stamp=pins();doc=frame.checked();tic=time.monotonic()
    assert not LOCK.exists()
    assert load(T/'played.json')['pins']==board.pins()
    assert sha(T/'commands.json')==load(T/'played.json')['actions'] and sha(T/'played.json')==load(T/'verified.json')['source']
    original=load(T/'commands.json')
    sessions={};audit=[];probe={};seen=set();signatures=set()
    with grid.world()as (guard,cls):
        groups=lists(doc,guard)
        for name in ('earlier','incoming'):
            rows=[];cost=collections.Counter()
            for level,seed in itertools.product(groups[name],TEACH):
                key=(level,seed);k=hx(key)
                r,y=teacher(key,guard,cls,doc,original[k])
                rows.append(r)
                for f in ('actions','native','queries','valid','win'):cost[f]+=y[f]
                if r['approved']:
                    cost['approved']+=len(r['steps'])
                    seen.add(y['mission'])
                    signatures.add((y['mission'],hx(r['steps'][0]['obs'])))
            assert len(rows)==224 and cost['win']==(195 if name=='earlier'else 145)
            audit.append(dict(group=name,**cost));sessions[name]=rows
            print('verified',name,audit[-1],round(time.monotonic()-tic,1),flush=True)
        reference=set(doc['entries'])
        for name in ('earlier','incoming','untrained'):
            counts=collections.Counter()
            for k in itertools.product(groups[name],SERVE):
                level,seed=k
                grid.check(guard,'baby',level,seed)
                x=frame.reading(cls,level,seed);assert x['case']==hx(k)
                assert x['case']not in probe and x['case']not in reference
                b=Board(k,guard,cls,True)
                try:
                    board.authorize(b,dict(entries={x['case']:x}))
                    assert b.calls==0 and not b.log
                finally:b.close()
                counts['goals']+=int(x['goal']in seen)
                counts['states']+=int((x['goal'],x['obs'])in signatures)
                x.update(group=name,familiar=int(x['goal']in seen),same_initial=int((x['goal'],x['obs'])in signatures),
                    conventional=int(level in groups['conventional']))
                probe[x['case']]=x
            print('checked',name,counts,round(time.monotonic()-tic,1),flush=True)
    assert len(probe)==896 and set(probe)==set(map(hx,entries(groups)))
    assert pins()==stamp and not LOCK.exists()
    OUT.mkdir(exist_ok=False,parents=True)
    print('verified',put(LOCK,dict(job=os.environ['SLURM_JOB_ID'],pins=stamp,attempts=audit,
             teaching=put(HISTORY,sessions),entries=put(PROMPTS,dict(entries=probe,groups=groups)),seconds=time.monotonic()-tic)))
    assert read()[0]==sessions
if __name__=='__main__':os.umask(0o077);run()
