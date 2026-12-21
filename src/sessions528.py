"""Isolated, ordered ScienceWorld clients. No generated plans or reward visibility."""
import sqlite3
from compare523 import (ROOT,Path,os,sys,json,time,hx,sha,put,setup,links,load,PROOF,FLOW,tempfile,base)
from reserve502 import pilot,check,RES
import collections,contextlib,concurrent.futures
OUT=ROOT/'results/program/528';REC=OUT/'verified.json';PLAN=ROOT/'notes/528_pre.md'
def pins():
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),PLAN,RES,PROOF,*[ROOT/k for k in links()]]}
def allocate():
    g=pilot();tests={r['t']:r['v']for r in load(FLOW)['items']}
    split=collections.defaultdict(list)
    for t,values in sorted(g['science'].items()):
        v=tests[t];assert v in values
        remain=sorted(set(values)-{v},key=lambda k:hx([10528,t,k]))
        m=min(6,len(remain)//2);assert m>=1
        for name,ids in zip(('fixtures','bank','probe','development'),([v],remain[:m],remain[m:2*m],remain[2*m:])):
            for u in ids:
                check(g,'science',t,u);split[name].append([t,u])
    assert sum(map(len,split.values()))==1286 and len(split['fixtures'])==16
    out={k:sorted(z,key=lambda x:hx([10528,'order',*x]))for k,z in split.items()}
    return out
def approved():
    v=load(REC)
    assert v['pins']==pins()and v['split']==allocate()
    assert v['match']==32
    return v['split']
def response(obs,info,rew,done):
    assert type(obs)==str and type(info['inv'])==type(info['look'])==str
    assert info['reward']==rew and -100<=info['score']<=100
    return dict(obs=obs,view=info['look'],inv=info['inv'],menu=info['valid'],score=info['score'],reward=rew,
                end=bool(done),moves=int(info['moves']))
def subset(y,menu=False):
    return {k:y[k]for k in (['obs','view','inv','menu']if menu else ['obs','view','inv'])}
def digest(y):
    return hx(dict(y,menu=sorted(y['menu'])))
def one_reset(w,t,v):
    w.load(t,v,simplificationStr=base.SIMPL,generateGoldPath=False)
    assert not w.goldPathGenerated and v in w.get_variations_train()
    x,info=w.reset();goal=w.get_task_description()
    assert not w.goldPathGenerated and info['reward']==info['score']and v==info['variationIdx'],(t,v,info['score'],info['variationIdx'])
    assert 0<=info['score']<=100 and not w.server.getCompleted()
    return goal,response(x,info,info['reward'],False)
def turn(w,cmd):
    assert cmd and len(cmd)<1024 and not w.goldPathGenerated
    x,r,done,z=w.step(cmd)
    return response(x,z,r,done)
class Clients:
    def __init__(self,env,thread,allowed):
        self.envs=env;self.pool=thread;self.g=pilot()
        self.ok=set(map(tuple,allowed));self.active=set();self.n=0;self.commands=0
    def reset(self,pairs):
        assert 0<len(pairs)<=len(self.envs) and set(map(tuple,pairs))<=self.ok
        for t,v in pairs:check(self.g,'science',t,v)
        group={i:self.pool.submit(one_reset,self.envs[i],*pair)for i,pair in enumerate(pairs)}
        self.active=set(group);self.n+=len(group)
        return {i:x.result()for i,x in group.items()}
    def step(self,actions):
        assert actions and set(actions)<=self.active
        group={i:self.pool.submit(turn,self.envs[i],a)for i,a in actions.items()}
        fresh={i:x.result()for i,x in group.items()}
        self.active-={i for i,y in fresh.items()if y['end']};self.commands+=len(group)
        return fresh
@contextlib.contextmanager
def sessions(keys,n=16,fixture=False):
    assert 1<=n<=20
    s=allocate()if fixture else approved()
    scope=s['fixtures']if fixture else s['bank']+s['probe']+s['development']
    assert set(map(tuple,keys))<=set(map(tuple,scope))
    with tempfile.TemporaryDirectory()as td:
        Env=setup(td)
        os.environ['JAVA_TOOL_OPTIONS']='-Xmx1g -XX:ActiveProcessorCount=1 -XX:+UseSerialGC -Djava.awt.headless=true'
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4,n))as pool,contextlib.ExitStack()as stack:
            # py4j chooses a fresh port. Start serially to avoid races on available-port detection.
            env=[]
            for j in range(n):
                w=Env(envStepLimit=100);stack.callback(w.close);env.append(w)
            yield Clients(env,pool,keys)
def verify():
    tic=time.monotonic();split=allocate();ref=load(PROOF)
    assert ref['pins']==links()and ref['totals']['texts']==16
    reference=ref['new'][0];keys=split['fixtures']
    print('panels',{k:len(v)for k,v in split.items()})
    rows=[];order={}
    with sessions(keys,16,True)as w:
        for j,block in enumerate((keys,keys[::-1])):
            x=w.reset(block)
            print('reset',j,round(time.monotonic()-tic,2),flush=True)
            state={i:[v]for i,(q,v)in x.items()}
            for cmd in ('look around','inventory','wait','look around'):
                step=w.step({i:cmd for i in w.active})
                for i,y in step.items():state[i].append(y)
            for i,(t,v)in enumerate(block):
                old=reference[t];hist=state[i]
                assert old['v']==v and old['goal']==x[i][0]
                assert [z['obs']for z in hist]==old['obs']
                assert [[z['reward'],z['end'],z['score']]for z in hist[1:]]==old['scores']
                path=[digest(z)for z in hist];menus=[hx(y['menu'])for y in hist]
                pub=[hx(subset(y))for y in hist]
                if not j:order[t]=path,menus,pub
                rows.append(dict(task=t,var=v,length=len(hist),round=j,initial=hist[0]['score'],states=path,menus=[len(z['menu'])for z in hist],
                                 menu_order=menus==order[t][1],same_states=path==order[t][0],same_view=pub==order[t][2]))
                assert pub==order[t][2]
            print('checked',j,len(rows),sum(r['same_states']for r in rows),round(time.monotonic()-tic,1),flush=True)
    print('done',put(REC,dict(pins=pins(),split=split,match=len(rows),items=rows,n=w.n,commands=w.commands,
             seconds=time.monotonic()-tic,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);verify()

