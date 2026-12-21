"""Full ALFWorld text training frame and cross-game isolation checks."""
import sqlite3
from trace499 import Path,ROOT,json,hx,sha,put,os,collections,zipfile
import re,sys,time,random,hashlib,gc
OUT=ROOT/'results/program/509'
DATA=ROOT/'external/cl-data/alfworld'
PACK=ROOT/'.bench/skills7791188.tar'
REF=ROOT/'external/cl-code/alfworld--alfworld'
WRAP=REF/'alfworld/agents/environment/alfred_tw_env.py'
PRE=ROOT/'notes/509_pre.md'
GAME=DATA/'game.zip';TASK=DATA/'task.zip'
def pins():
    a={str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),GAME,TASK,WRAP,PRE,PACK,REF/'configs/eval_config.yaml']}
    assert a[str(PACK.relative_to(ROOT))]=='1398df076810ff49ceaeeb3ee35c3fb085b0f3d212b5486822106070805f8056'
    assert sha(GAME)=='5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf'
    assert sha(TASK)=='25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc'
    return a
def engine():
    import textworld
    from textworld.envs.pddl import PddlEnv
    from alfworld.agents.environment import alfred_tw_env as source
    assert sha(source.__file__)==sha(WRAP)
    return source.AlfredDemangler(PddlEnv(textworld.EnvInfos(won=True,admissible_commands=True)),shuffle=False)
def parts(path):
    root,split,task,trial,kind=path.split('/')
    assert root=='json_2.1.1'and split=='train'and kind=='game.tw-pddl'
    return task.split('-')[0],int(task.split('-')[-1])
def keys():
    from alfworld.agents.environment import alfred_tw_env as source
    with zipfile.ZipFile(GAME)as game,zipfile.ZipFile(TASK)as task:
        names=set(task.namelist())
        frame=[p for p in game.namelist()if p.endswith('/game.tw-pddl')]
        counts=collections.Counter(p.split('/')[1]for p in frame)
        keep=[];skip=collections.Counter()
        for path in frame:
            if path.split('/')[1]!='train':continue
            t,r=parts(path)
            assert t in set(source.TASK_TYPES.values())
            assert path.replace('game.tw-pddl','traj_data.json') in names
            if 'movable'in path or 'Sliced'in path:skip['unsupported']+=1;continue
            if not json.loads(game.read(path)).get('solvable'):skip['unsolvable']+=1;continue
            keep.append(path)
    return sorted(keep,key=lambda p:hx([509,p])),dict(counts),dict(skip)
def data(z,path):
    parts(path)
    d=json.loads(z.read(path));assert d['solvable']
    return {k:d[k]for k in ('pddl_domain','pddl_problem','grammar')}
def text(state):
    feedback=state['feedback']
    opts=state['admissible_commands']
    assert isinstance(feedback,str)and all(isinstance(c,str)for c in opts)
    assert opts==sorted(set(opts))
    return (feedback,list(opts))
class Game:
    def __init__(self,e,row):
        self.e=e
        self.e.load(row)
        first=e.reset()
        assert not first['won']
        self.initial=self.state=text(first)
        self.done=False;self.turn=0
        intro,mission=self.initial[0].split('Your task is to: ')
        self.mission=mission.strip();self.intro=intro.strip()
    def step(self,action):
        assert not self.done and self.turn<50 and isinstance(action,str)
        state,r,d=self.e.step(action)
        assert (bool(d)==bool(state['won']))and int(r)==int(state['won'])
        self.done=bool(d);self.state=text(state);self.turn+=1
        return self.state,self.done
def fixtures(keep):
    groups=collections.defaultdict(list)
    for k in keep:groups[parts(k)[0]].append(k)
    return [k for t in sorted(groups)for k in groups[t][:8]]
def exercise(g,i):
    feedback,options=g.state
    prefix=['nonexistent 509','look','inventory']
    if i<3:action=prefix[i]
    else:
        if i%3==0:pool=[v for v in options if v.startswith('go to ')]
        else:pool=[v for v in options if not v.startswith(('go to ','look','inventory'))]
        action=min(pool or options,key=lambda a:hx([g.mission,i,a]))
    return action,g.step(action)
def test():
    from importlib.metadata import version
    p=pins();start=time.time()
    keep,counts,skip=keys();fix=fixtures(keep)
    print('counts',counts,len(keep),skip,collections.Counter(parts(x)[0]for x in keep))
    assert len(fix)==48
    with zipfile.ZipFile(GAME)as z:samples=[data(z,k) for k in fix]
    engines=[engine()for _ in fix]
    games=[Game(e,d)for e,d in zip(engines,samples)]
    traces=[[g.initial]for g in games]
    for j in range(12):
        for g,tr in zip(games,traces):
            if not g.done:tr.append(exercise(g,j))
    print('sample',len(games),sum(len(t)-1 for t in traces))
    errors=[];other=[];summary=[]
    e=engine()
    for k,d,ref in zip(fix,samples,traces):
        game=Game(e,d)
        steps=[game.initial]
        for j in range(12):
            if not game.done:steps.append(exercise(game,j))
        if steps!=ref:errors.append(k)
        summary.append(dict(level=parts(k)[0],sizes=[len(game.initial[1])]+[len(z[0][1])for _,z in steps[1:]],
                            invalid=steps[1][1][0][0],path=hx(k),trace=hx(steps),end=game.done))
    print('mismatches',len(errors))
    report=dict(n=len(keep),names=counts,exclusions=skip,games=keep,fixtures=fix,pins=p,validation=summary,mismatch=errors,
        time=time.time()-start,job=os.environ['SLURM_JOB_ID'],packages={d:version(d) for d in ('alfworld','textworld')})
    print(put(OUT/'frame.json',report))
if __name__=='__main__':
    os.umask(0o077);test()
