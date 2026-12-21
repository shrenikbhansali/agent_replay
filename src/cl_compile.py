"""A small typed language for learning which Boolean field to refresh on offer changes.

Only the environment can observe a hypothetical future record before the call. All
scores in this finite simulator come from measured checkpoints in study 162.
"""
from cl_hits_report import *
from dataclasses import dataclass
from typing import Optional
from itertools import combinations

STEPS=8
VISITS=3
PLAIN=('stale','uncached','version','warm','agree','warm_agree')
ADAPT=('project','past_project','random','early','late','early1','late1','question','shared','keywords','oracle')
POLICIES=(*PLAIN,*ADAPT)
def toggle(b,j):
    mask=[(1,0),(0,1),(1,1)][j]
    return tuple(x^v for x,v in zip(b,mask))
@lru_cache(None)
def changes(s,i,j):
    r=roll('release calendar',s,i)
    todo=[j]
    while len(todo)<STEPS:todo+=r.sample(range(3),3)
    b=db()[i]['observed'];history=[]
    for k in todo[:STEPS]:
        b=toggle(b,k);history.append(b)
    return tuple(history)
@dataclass
class Environment:
    """An offer-scoped tool. The runtime receives the release number and this callable API."""
    slot:int
    current:tuple
    calls:int=0
    def read(self):
        self.calls+=1
        return self.current
    def reward(self,proposal):
        return int(self.current[self.slot]==proposal)

@dataclass
class Reader:
    scores:np.ndarray
    calls:int=0
    def consult(self,b):
        self.calls+=1
        z=self.scores[BOARDS.index(b)]
        return float(z[1])-float(z[0])
    def decision(self,b):
        return int(self.consult(b)>0)
    def choose(self,coin,two):
        z=self.consult((1,0))
        if not two:return int(z<=0)
        v=self.consult((0,1))
        return coin if z==v else int(v>z)

@dataclass
class Runtime:
    """Compile a rule on successful admission and recompile only on observed feedback."""
    policy:str
    version:int
    reply:int
    options:tuple
    live:Reader
    prior:Reader
    field:Optional[int]=None
    revisions:int=0
    @classmethod
    def start(cls,name,row,reply,z,prior,pre,coin,external=None):
        assert name in POLICIES
        q=cls(name,0,reply,tuple(candidates(row,reply)),Reader(z),Reader(prior))
        assert q.options
        extra=0
        if name in ADAPT:
            if len(q.options)==1:q.field=q.options[0]
            elif name in ('early','late','early1','late1'):
                reader=Reader(pre if name.startswith('early')else z)
                q.field=reader.choose(coin,not name.endswith('1'))
                extra=reader.calls
            elif name=='random':q.field=coin
            elif name in ('question','keywords','oracle','shared'):
                assert external in q.options
                q.field=external
            if q.field is not None:
                assert row[q.field]==reply
        return q,extra
    def recompile(self,field):
        assert self.policy=='shared'
        if len(self.options)>1 and self.field!=field:
            assert field in self.options
            self.field=field
            self.revisions+=1
    def infer(self,row):
        k=self.policy
        if k=='uncached' or k=='version':return self.live.decision(row)
        if k=='warm':return self.prior.decision(row)
        if k in ('agree','warm_agree'):
            if row[0]==row[1]:return row[0]
            return (self.live if k=='agree'else self.prior).decision(row)
        assert k in ADAPT
        if self.field is not None:
            assert self.field in self.options
            return row[self.field]
        assert k in ('project','past_project') and len(self.options)==2
        if row[0]==row[1]:return row[0]
        return (self.live if k=='project' else self.prior).decision(row)
    def turn(self,version,tool,reward,feedback):
        # No new data reach a warm hit. Uncached is a fixed policy on every visit.
        row=None
        if self.policy=='stale' or (self.policy!='uncached' and self.version==version):
            act=self.reply
        else:
            row=tool()
            act=self.infer(row)
        success=reward(act) if feedback else None
        self.version=version
        self.reply=act if success!=0 else 1-act
        if feedback and row is not None and self.policy in ADAPT:
            opt=tuple(j for j in self.options if row[j]==self.reply)
            assert opt
            if opt!=self.options:
                assert len(opt)==1
                self.revisions+=1;self.options=opt;self.field=opt[0]
        return act

def direct_words(domain,q):
    # Explicitly supervised hand-written vocabulary, fixed before inspecting compile outcomes.
    words={
      'Homes_1':(('pet','animal','dog','cat'),('furnish','furniture','appliance')),
      'Travel_1':(('cost','free','charge','pay','fee','ticket','price','entrance','admission'),('kid','child','famil','young','minor','boy','girl','baby','babies','son','daughter')),
      'Restaurants_1':(('music','live','band','entertain','play','sing'),('alcohol','wine','liquor','cocktail','drink','beer','bar','spirits','booze','beverage'))}
    weights=[sum(a in norm(q)for a in side)for side in words[domain]]
    return int(weights[1]>weights[0])

@lru_cache(None)
def transfer(s,service,known):
    # Labels in known are determined solely by stored interactions and binary feedback.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    p=ids(s,'B',(service,))
    y=[k for i,k in known]
    if len(set(y))<=1:return {i:y[0]if y else 0 for i in p}
    def x(i):return norm(db()[i]['q'])
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),lowercase=True)
    tr=v.fit_transform([x(i)for i,h in known]);te=v.transform(list(map(x,p)))
    m=LogisticRegression(C=10.,max_iter=300,class_weight='balanced').fit(tr,y)
    return {i:int(j)for i,j in zip(p,m.predict(te))}
def shared(s,opts):
    proposals={}
    for service in SERVICES:
        known=tuple((i,opts[i][0])for i in ids(s,'B',(service,))if len(opts[i])==1)
        proposals.update(transfer(s,service,known))
    return proposals

def rollout(s,z,history,name,feedback,j,style=0):
    pool=ids(s,'B')
    proposals=shared(s,{i:r['options']for i,r in history.items()}) if name=='shared' else {}
    actors={};cost={};steps={}
    for i in pool:
        info=db()[i]
        k=order(s).index(info['domain'])
        # No model or field label is needed to compile a uniquely identified source.
        ext=None
        if name=='question':ext=lexical(s)[i]
        if name=='keywords':ext=direct_words(info['domain'],info['q'])
        if name=='oracle':ext=info['truth']
        if name=='shared':ext=proposals[i]
        actors[i],cost[i]=Runtime.start(name,info['observed'],history[i]['y'],z[3][style,i],z[0][style,i],
                z[k][style,i],roll('cache tie',s,i).randrange(2),ext)
        steps[i]=[]
    for h in range(STEPS):
        for i,p in actors.items():
            state=changes(s,i,j)[h]
            task=Environment(db()[i]['truth'],state)
            guesses=[]
            for vis in range(VISITS):
                a=p.turn(h+1,task.read,task.reward,feedback)
                guesses.append(task.reward(a))
            assert task.calls==(VISITS if name=='uncached' else 0 if name=='stale' else 1)
            if feedback and name!='uncached':assert all(guesses[1:])
            if not feedback:assert len(set(guesses))==1
            steps[i].append(guesses)
        if name=='shared'and feedback and h<STEPS-1:
            suggestions=shared(s,{i:p.options for i,p in actors.items()})
            for i,p in actors.items():p.recompile(suggestions[i])
    trace=[]
    for i,p in actors.items():
        cold=[v[0]for v in steps[i]]
        if feedback and name in ADAPT:
            assert sum(cold)>=STEPS-1 and all(cold[1:])
            assert len(p.options)==1 and p.field==db()[i]['truth']
        tool=(0 if name=='stale'else VISITS if name=='uncached'else 1)*STEPS
        lm=p.live.calls+p.prior.calls
        first_change=int(j==db()[i]['truth'])
        trace.append(dict(i=i,domain=db()[i]['domain'],toggle=j,target_changed=first_change,ambiguous=int(len(history[i]['options'])>1),
                first=cold[0],later=sum(cold[1:])/(STEPS-1),all_success=min(cold),accuracy=sum(cold)/STEPS,
                error=STEPS-sum(cold),all_visits=sum(sum(q)for q in steps[i])/(VISITS*STEPS),
                compile_cost=cost[i],execution_cost=lm,total_cost=cost[i]+lm,tool=tool,revisions=p.revisions,
                correct_binding=int(p.field==db()[i]['truth'])if p.field is not None else -1,
                **{'q'+str(j):v for j,v in enumerate(cold)}))
    return trace

