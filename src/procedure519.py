"""A fixed household procedure using only prior public responses and the initial instruction."""
from trace499 import ROOT,sha,hx,os,json,Path,collections,put
import re,ast,sys,time
from functools import lru_cache
from rooms518 import panels,pool,parts,FILE,PROOF,pins
BASE=ROOT/'results/program/519'
PLAN=ROOT/'notes/519_pre.md'
PUBLIC=ROOT/'external/cl-code/alfworld--alfworld/alfworld/gen/constants.py'
LIMIT=50
def materials():
    return [Path(__file__),PUBLIC,PLAN,FILE,PROOF,*[ROOT/k for k in pins()]]
def hashes():
    return {str(f.relative_to(ROOT)):sha(f)for f in materials()}
@lru_cache(1)
def objects():
    for item in ast.parse(PUBLIC.read_text()).body:
        if isinstance(item,ast.Assign)and len(item.targets)==1 and getattr(item.targets[0],'id','')=='OBJECTS':
            return {k.lower()for k in ast.literal_eval(item.value)}
    raise ValueError('No public object vocabulary')
def mission(intro):return intro.split('Your task is to: ')[1].strip()
def visible(text):return re.findall(r'\b([a-z0-9]+ \d+)\b',text.lower())
def noun(x):return x.split()[0]
def extract(intro):
    places=visible(intro.split('Your task is to: ')[0]);goal=mission(intro)
    words=re.findall('[a-z]+',goal.lower())
    verb=next((a for a in words if a in ('heat','hot','cool','clean')),None)
    if verb=='hot':verb='heat'
    target=next((w for w in words[:-1]if w in objects()),None)
    flag='light'if words[0]in ('examine','look')else 'two'if 'two'in words else verb or 'put'
    return dict(places=places,goal=goal,target=target,flag=flag,destination=words[-1],verb=verb)
# A small, authored association table. It is fixed across games.
PREF=[
 ('desklamp','desk sidetable dresser'),
 ('floorlamp','sofa armchair sidetable'),
 ('laptop cellphone keychain creditcard watch remotecontrol cd book pencil pen alarmclock statue','desk sidetable coffeetable bed dresser sofa shelf drawer'),
 ('baseballbat basketball pillow cushion newspaper','bed sofa armchair sidetable shelf desk'),
 ('cloth tissuebox spraybottle soapbottle soapbar handtowel toiletpaper towel','countertop toilet sinkbasin bathtubbasin cabinet towelholder handtowelholder toiletpaperhanger shelf'),
 ('potato apple lettuce tomato egg bread','countertop fridge diningtable sidetable cabinet sinkbasin'),
 ('spatula spoon knife butterKnife fork ladle','drawer countertop diningtable sinkbasin cabinet'),
 ('mug cup glassbottle plate pan bowl pot dishsponge kettle saltshaker peppershaker','countertop cabinet diningtable sinkbasin stoveburner fridge drawer')]
def prior(target):
    return next((v.split()for k,v in PREF if target in k.lower().split()),'countertop desk sidetable coffeetable diningtable dresser bed shelf sofa toilet sinkbasin cabinet drawer'.split())
def choose(mode,event):
    prefs=prior(event['item'])if mode=='human'else []
    assert mode in ('human','hash')
    def rank(x):
        k=noun(x)
        return prefs.index(k)if k in prefs else len(prefs),hx(['519',event['goal'],event['item'],x])
    return min(event['options'],key=rank)
class Stop(Exception):pass
class Procedure:
    def __init__(self,text):
        self.info=extract(text);self.current=None;self.checked={};self.taken=set()
        self.moves=[];self.messages=[];self.first=None
        self.phase=None;self.it=self.program()
    def step(self,cmd):
        self.moves.append(cmd)
        response=yield dict(kind='cmd',cmd=cmd,phase=self.phase)
        self.messages.append(response)
        return response
    def go(self,x,look):
        text='Nothing happens.'
        if self.current!=x:
            text=yield from self.step('go to '+x)
            self.current=x
        if look:
            if text.startswith('Nothing happens.'):text=yield from self.step('examine '+x)
            if 'closed'in text.lower():text=yield from self.step('open '+x)
            self.checked[x]=visible(text.lower().split('you see ')[-1])if 'you see 'in text.lower()else []
    def first_place(self,where):
        slots=[p for p in self.info['places']if noun(p)==where]
        if not slots:raise Stop('missing destination')
        return self.current if self.current in slots else slots[0]
    def find(self,item):
        self.phase='find '+item
        while True:
            hits=[(p,k)for p,v in self.checked.items()for k in v if noun(k)==item and k not in self.taken]
            if hits:
                p,k=min(hits,key=lambda v:v[0]!=self.current)
                yield from self.go(p,False)
                if self.first is None:self.first=len(self.moves)
                return p,k
            opts=[p for p in self.info['places']if p not in self.checked]
            if not opts:raise Stop('search exhausted')
            pick=yield dict(kind='loc',goal=self.info['goal'],item=item,options=opts)
            assert pick in opts
            yield from self.go(pick,True)
    def program(self):
        try:
            info=self.info;target=info['target'];tool=info['verb'];goal=info['destination']
            if not target or not info['places']:raise Stop('parse failure')
            for i in range(1+int(info['flag']=='two')):
                slot,what=yield from self.find(target)
                self.phase='take'
                answer=yield from self.step('take '+what+' from '+slot)
                if answer.startswith('Nothing happens.'):raise Stop('take failure')
                self.taken.add(what)
                if info['flag']=='light':
                    _,lamp=yield from self.find(goal)
                    self.phase='light'
                    yield from self.step('use '+lamp)
                    raise Stop('light failure')
                if tool:
                    self.phase=tool
                    appliance=self.first_place({'heat':'microwave','cool':'fridge','clean':'sinkbasin'}[tool])
                    yield from self.go(appliance,False)
                    response=yield from self.step(tool+' '+what+' with '+appliance)
                    if response.startswith('Nothing happens.'):raise Stop('transformation failure')
                self.phase='deliver'
                dest=self.first_place(goal);yield from self.go(dest,True)
                response=yield from self.step('move '+what+' to '+dest)
                if response.startswith('Nothing happens.'):raise Stop('delivery failure')
            raise Stop('unfinished')
        except Stop as e:yield dict(kind='done',reason=str(e))
    def next(self,response=None):return self.it.send(response)
class Attempt:
    def __init__(self,state,mode):
        assert state[-1]is False
        self.mode=mode;self.initial=state;self.state=state;self.goal=mission(state[0])
        self.moves=[];self.decisions=[];self.stop=None;self.script=None;self.event=None
        if mode!='direct':
            self.script=Procedure(state[0]);self.event=self.script.next()
            if self.event['kind']=='done':self.stop=self.event['reason']
    def needs(self):
        return not self.stop and (self.mode=='direct' or self.event['kind']=='loc')
    def command(self,data=None):
        assert self.stop is None
        if self.needs():
            assert data is not None and 'action'in data
            self.decisions.append(dict(at=len(self.moves),**data))
            if self.mode=='direct':return data['action']
            self.event=self.script.next(data['action'])
        else:assert data is None
        assert self.event['kind']=='cmd'
        return self.event['cmd']
    def update(self,cmd,step):
        obs,menu,done=step
        self.moves.append((cmd,hx(self.state),int(cmd in self.state[1]),obs,hx(menu),bool(done)))
        self.state=step
        if done:self.stop='solved'
        elif len(self.moves)>=LIMIT:self.stop='limit'
        elif self.script is not None:
            self.event=self.script.next(obs)
            if self.event['kind']=='done':self.stop=self.event['reason']
    def outcome(self):
        assert self.stop
        return dict(goal=self.goal,initial=hx(self.initial),moves=self.moves,decisions=self.decisions,
             reason=self.stop,success=int(self.state[-1]),first=self.script.first if self.script else None)
def play(keys,cluster,mode,reader=None):
    games={i:Attempt(y,mode)for i,y in cluster.reset(keys).items()}
    for j in range(LIMIT):
        live={i:g for i,g in games.items()if not g.stop}
        if not live:break
        need={i:g for i,g in live.items()if g.needs()}
        if reader is None:
            selected={i:dict(action=choose(mode,g.event),digest=hx(g.event))for i,g in need.items()}
        else:selected=reader(need)
        assert set(selected)==set(need)
        actions={i:g.command(selected.get(i))for i,g in live.items()}
        result=cluster.step(actions)
        for i,g in live.items():g.update(actions[i],result[i])
    return [g.outcome()for g in games.values()]
def collect(keys,folder,modes,policy=None):
    start=time.monotonic()
    times=[];count=0
    with pool(3,keys)as cluster,(folder/'history.jsonl').open('x')as file:
        for mode in modes:
            for j in range(0,len(keys),24):
                t=time.monotonic();subset=keys[j:j+24]
                out=play(subset,cluster,mode,policy)
                for k,e in zip(subset,out):
                    print(json.dumps([hx(k),mode,e],allow_nan=False,separators=(',',':')),file=file)
                count+=len(out);file.flush()
                times.append(dict(mode=mode,pos=j,n=len(out),seconds=time.monotonic()-t))
                print('batch',mode,j,len(out),sum(len(x['moves'])for x in out),round(time.monotonic()-start,2),flush=True)
    return dict(job=os.environ['SLURM_JOB_ID'],groups=hx(keys),n=count,trace=sha(folder/'history.jsonl'),
              times=times,workers=cluster.stats,wall=time.monotonic()-start)
def fixed():
    keys=panels()['bank'];assert len(keys)==120
    folder=BASE/'fixed';folder.mkdir(parents=True,exist_ok=False)
    pins=hashes()
    report=collect(keys,folder,['hash','human'])
    print(put(folder/'complete.json',dict(**report,pins=pins)))
if __name__=='__main__':
    os.umask(0o077);fixed()
