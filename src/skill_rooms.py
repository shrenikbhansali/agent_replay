"""ALFWorld interface. The agent sees text, success and nothing else."""
from pathlib import Path
import os,json,zipfile,random,re,time,hashlib
from skill_nouns import EXCLUDE,ROOT,DST
DATA=ROOT/'external/cl-data/alfworld'
def ghash(s):
    return hashlib.sha256(s.encode()).hexdigest()
def games(split='train'):
    with zipfile.ZipFile(DATA/'game.zip') as z:
        paths=[path for path in z.namelist() if path.endswith('/game.tw-pddl')and path.split('/')[1]==split]
        for path in sorted(paths,key=lambda x:ghash(x+'226')):
            if any(v in path.lower() for v in ('movable','sliced',*EXCLUDE)):continue
            d=json.loads(z.read(path))
            if not d.get('solvable'):continue
            yield path,{k:d[k] for k in ('grammar','pddl_domain','pddl_problem')}

class Play:
    def __init__(self):
        from textworld.envs.pddl import PddlEnv
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
        self.world=AlfredDemangler(PddlEnv())
    def load(self,d):
        assert set(d)=={'grammar','pddl_domain','pddl_problem'}
        self.world.load(d)
        self.log=[]
        x=self.world.reset()
        self.initial=x['feedback']
        self.done=bool(x['won'])
        return self.initial
    def step(self,a):
        assert not self.done
        x,r,d=self.world.step(a)
        self.done=bool(x['won'])
        self.log.append((a,x['feedback'],self.done))
        return x['feedback']

def list_places(s):
    return re.findall(r'\b([a-zA-Z]+ \d+)\b',s.split('Your task is to:')[0].lower())

def inspect(game):
    places=list_places(game.initial)
    assert len(places)==len(set(places))>0
    for place in places:
        s=game.step('go to '+place)
        if s=='Nothing happens.':s=game.step('examine '+place)
        if 'closed' in s.lower():s=game.step('open '+place)
        yield place,s

if __name__=='__main__':
    import itertools
    random.seed(1)
    game=Play()
    t=time.time()
    for k,(p,d) in enumerate(itertools.islice(games(),14)):
        s=game.load(d)
        print('START',k,s if k<2 else s[-92:])
        for where,result in inspect(game):
            if k<1:print(where,result)
        print('STEPS',len(game.log),'SECONDS',time.time()-t)

