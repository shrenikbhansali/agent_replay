"""First-party ALFWorld executor. Only the policy interface sees feedback text."""
from skill_search import (Task,ti,li,rank,prior,shuffled,ghash,EXCLUDE,ROOT,DST)
from skill_rooms import Play,games
import numpy as np
import re,random,os,json,time,traceback,itertools
from concurrent.futures import ProcessPoolExecutor

class Halt(Exception):pass
class Agent:
    def __init__(self,s,robot,score,seed,cap,override=None):
        self.call=robot
        self.task=task=Task.parse(s)
        words=s.split('Your task is to: ')[1].lower().strip().strip('.').split()
        self.target=task.name
        assert self.target not in EXCLUDE
        self.times=2 if 'two'in words else 1
        self.verb=next((k for k in ('heat','hot','cool','clean')if k in words),None)
        if self.verb=='hot':self.verb='heat'
        self.lamp=words[0]in ('examine','look')
        self.goal=words[-1]
        assert self.goal in (ti if self.lamp else li),words
        self.current=None
        self.remember={}
        self.spent=0
        self.cap=cap
        self.taken=set()
        self.visits=[]
        self.first=None
        self.inventory=None
        self.picks=[]
        self.score=score
        self.seed=seed
        self.override=override
        self.solved=False
        self.last=''
    def act(self,action):
        if self.spent>=self.cap:raise Halt('budget')
        msg,success=self.call(action)
        self.spent+=1
        if success:
            self.solved=True
            raise Halt('win')
        self.last=msg
        return msg
    def visit(self,idx,inspect=True):
        name=self.task.places[idx]
        if idx!=self.current:
            s=self.act('go to '+name)
            self.current=idx
        else:s='Nothing happens.'
        if not inspect:return s
        if s=='Nothing happens.':s=self.act('examine '+name)
        if 'closed'in s.lower():s=self.act('open '+name)
        if 'you see 'not in s.lower():raise Halt('no view')
        items=re.findall(r'\b([a-z0-9]+ \d+)\b',s.lower().split('you see ')[-1])
        self.remember[idx]=[w for w in items if w.split()[0]in ti]
        return s
    def at(self,goal):
        return sorted((i for i,x in enumerate(self.task.places) if x.startswith(goal+' ')),
                      key=lambda i:(i!=self.current,i))
    def order(self,target):
        heap=self.score[ti[target]]
        seq=sorted(shuffled(self.task,self.seed),key=lambda j:-heap[self.task.types[j]])
        if self.override is not None and target==self.target:seq=self.override
        assert sorted(seq)==list(range(len(self.task.types)))
        return seq
    def candidates(self,i,target):
        return [x for x in self.remember[i]if x.split()[0]==target and x not in self.taken]
    def find(self,target):
        seq=self.order(target)
        seen=[i for i in seq if i in self.remember and self.candidates(i,target)]
        unseen=[i for i in seq if i not in self.remember]
        for i in seen+unseen:
            if i not in self.remember:
                self.visits.append([target,i])
                self.visit(i)
            elif self.current!=i:self.visit(i,False)
            cand=self.candidates(i,target)
            if cand:
                if self.first is None:
                    self.first=dict(calls=self.spent,n=len(self.visits),index=i)
                return cand[0],self.task.places[i]
        raise Halt('target missing '+target)
    def perform(self):
        for repetition in range(self.times):
            what,loc=self.find(self.target)
            if self.act('take '+what+' from '+loc)=='Nothing happens.':raise Halt('take')
            self.taken.add(what)
            self.picks.append(what)
            if self.lamp:
                lamp,_=self.find(self.goal)
                self.act('use '+lamp)
                raise Halt('lamp')
            if self.verb:
                device={'heat':'microwave','cool':'fridge','clean':'sinkbasin'}[self.verb]
                sources=self.at(device)
                if not sources:raise Halt('no '+device)
                slot=sources[0]
                self.visit(slot,False)
                cmd=f'{self.verb} {what} with {self.task.places[slot]}'
                if self.act(cmd)=='Nothing happens.':raise Halt(self.verb)
            dest=self.at(self.goal)
            if not dest:raise Halt('no '+self.goal)
            i=dest[0]
            self.visit(i)
            msg=self.act(f'move {what} to {self.task.places[i]}')
            if msg=='Nothing happens.':raise Halt('put')
        raise Halt('unfinished')
    def solve(self):
        try:self.perform()
        except Halt as e:
            return dict(result=str(e),win=self.solved,commands=self.spent,first=self.first,visits=self.visits,picks=self.picks,
               type=('light'if self.lamp else self.verb if self.verb else 'two'if self.times==2 else 'put'))
def execute(world,initial,z,seed,cap=50,order=None):
    def call(cmd):return world.step(cmd),world.done
    status=Agent(initial,call,z,seed,cap,order).solve()
    assert world.done==status['win'] and len(world.log)==status['commands']
    return status
def pilot(args):
    i,name,data=args
    try:
        random.seed(int(ghash(name+'stage227')[:8],16))
        game=Play()
        initial=game.load(data)
        status=execute(game,initial,prior('olmo7'),228)
        return dict(index=i,initial=initial,log=game.log,**status)
    except Exception:return dict(index=i,error=traceback.format_exc())
def first(n):
    timer=time.monotonic()
    work=((i,p,d) for i,(p,d) in enumerate(itertools.islice(games(),n)))
    path=DST/'native'
    path.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.environ['SLURM_CPUS_PER_TASK']))as ex:
        results=list(ex.map(pilot,work))
    from collections import Counter
    print(n,Counter((x.get('type'),x.get('result'))for x in results),round(time.monotonic()-timer,2))
    for x in [x for x in results if 'error'in x][:1]:print(x['error'])
    for x in [x for x in results if x.get('win')is False][:3]:
        print(x['index'],x['initial'].split('to: ')[-1],x['result'],x['log'][-4:])
    (path/f"pilot_{os.environ['SLURM_JOB_ID']}.json").write_text(json.dumps(results,indent=1)+'\n')
if __name__=='__main__':
    import sys
    first(int(sys.argv[1]))
