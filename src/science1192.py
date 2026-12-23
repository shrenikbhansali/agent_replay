"""Generate ScienceWorld bank plans, then verify them with expert mode disabled."""
import sqlite3,sys,os,json,time,collections,tempfile,contextlib,gzip,concurrent.futures
from pathlib import Path
import sessions528 as s
from compare523 import setup
from trace499 import ROOT,hx,sha,put
from bxproof import load,freeze
OUT=ROOT/'results/program/1192'
PLAN=ROOT/'notes/1192_pre.md'
TYPES=ROOT/'results/program/614/verified.json'
CAP=100
def pins():
    return {**s.pins(),**{str(p.relative_to(ROOT)):sha(p)for p in
           [TYPES,s.REC,Path(__file__),Path(s.__file__),ROOT/'src/protocol614.py',PLAN,ROOT/'src/bxproof.py']}}
def split():
    legacy=s.approved();guard=s.pilot()
    sizes=load(TYPES)['science']['task_sizes']
    assert len(sizes)==30 and sum(z['train']for z in sizes.values())==3592
    sides={'bank':[],'probe':[],'extra':[]};fold={}
    for t,d in sorted(sizes.items()):
        assert d['train']==2*(d['total']//4)
        ids=set(range(d['train']))-set(guard['withheld'].get(t,[]))
        if t in guard['science']:
            assert ids==set(guard['science'][t])
            first=lambda k:[v for k0,v in legacy[k]if k0==t]
            bank=first('bank')+first('development')[:6]
            probe=first('probe')
            ids-=set(first('fixtures'))
        else:
            order=sorted(ids,key=lambda v:hx([1192,t,v]))
            n=min(6,len(order)//2)
            probe,bank=order[:n],order[n:n+12]
        assert len(bank)>0 and len(probe)>0 and not set(bank)&set(probe)
        assert set(bank+probe)<=ids and len(set(bank+probe))==len(bank+probe)
        for i,v in enumerate(sorted(bank,key=lambda x:hx([1192,'fold',t,x]))):
            fold[(t,v)]=i%2
        for group,items in [('bank',bank),('probe',probe),('extra',ids-set(bank+probe))]:
            sides[group].extend((t,v)for v in items)
    return {k:sorted(v,key=lambda p:hx([1192,k,*p]))for k,v in sides.items()},fold
def allowed(t,v,scope):
    assert (t,v)in scope
    return True
def reset(w,t,v,scope):
    assert allowed(t,v,scope)
    w.load(t,v,simplificationStr='',generateGoldPath=False)
    assert not w.goldPathGenerated and v in w.get_variations_train()
    text,info=w.reset()
    assert info['variationIdx']==v and info['reward']==info['score']and not w.goldPathGenerated
    return w.get_task_description(),s.response(text,info,info['reward'],bool(w.server.getCompleted()))
def trim(y):
    return dict(s.subset(y),score=y['score'],end=y['end'],moves=y['moves'],reward=y['reward'])
def episode(w,t,v,seq,scope):
    goal,y=reset(w,t,v,scope)
    start=trim(y);steps=[]
    for cmd in seq[:CAP]:
        if y['end']:break
        assert isinstance(cmd,str)and 0<len(cmd)<1024
        listed=cmd in y['menu']
        y=s.turn(w,cmd)
        steps.append([cmd,trim(y),listed])
    return dict(task=t,variation=v,goal=goal,initial=start,steps=steps,points=y['score'],
                won=y['score']==100,end=y['end'])
def gold(w,t,v,scope):
    assert allowed(t,v,scope)
    w.load(t,v,simplificationStr='',generateGoldPath=True)
    assert w.goldPathGenerated and v in w.get_variations_train()
    seq=w.get_gold_action_sequence()
    assert isinstance(seq,list)
    res=episode(w,t,v,seq,scope)
    return dict(res,plan=seq)
@contextlib.contextmanager
def clients(n,limit=4):
    assert 1<=n<=20
    with tempfile.TemporaryDirectory()as folder:
        Env=setup(folder)
        os.environ['JAVA_TOOL_OPTIONS']='-Xmx1400m -XX:ActiveProcessorCount=1 -XX:+UseSerialGC -Djava.awt.headless=true'
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(limit,n))as pool,contextlib.ExitStack()as stack:
            env=[]
            for j in range(n):
                w=Env(envStepLimit=CAP)
                stack.callback(w.close)
                env.append(w)
            yield pool,env
def panel(which):
    parts,fold=split();bank=parts['bank']
    if which=='screen':
        used=set()
        return [p for p in bank if p[0]not in used and not used.add(p[0])]
    if which=='full':return bank
    index,total=map(int,which.split('-'))
    assert 0<=index<total
    return bank[index::total]
def getrows(f):
    with gzip.open(f,'rt')as stream:return [json.loads(line)for line in stream]
def compare(w,t,v,scope,old):
    item=episode(w,t,v,old['plan'],scope)
    assert item['goal']==old['goal']and item['initial']==old['initial']
    assert item['won']==old['won']and item['points']==old['points']and item['end']==old['end'],(t,v,item['points'],old['points'])
    for (a,y,_),(b,z,_)in zip(item['steps'],old['steps'],strict=True):
        assert a==b and y==z,(t,v,a,hx(y),hx(z))
    return old
def run(which,job,check):
    start=time.monotonic();scope=set(split()[0]['bank']);keys=panel(which)
    assert job.isdigit()and len(keys)>0 and set(keys)<=scope
    path=OUT/job;traces=path/'episodes.jsonl.gz';source=pins()
    if check:
        orig=load(path/'complete.json')
        assert job!=os.environ['SLURM_JOB_ID']and orig['sources']==source and orig['sha']==sha(traces)
        old=getrows(traces)
        assert [(z['task'],z['variation'])for z in old]==keys
    else:path.mkdir(parents=True)
    rows=[];n=4
    with clients(n)as (pool,env),gzip.open(traces,'rt'if check else'xt',compresslevel=3)as f:
        for j in range(0,len(keys),n):
            todo=[pool.submit(compare,env[i],t,v,scope,old[j+i])if check else pool.submit(gold,env[i],t,v,scope)
                       for i,(t,v)in enumerate(keys[j:j+n])]
            for future in todo:
                z=future.result()
                if not check:print(json.dumps(z,separators=(',',':')),file=f);f.flush()
                rows.append(z)
                print(which,len(rows),z['task'],len(z['plan']),z['points'],int(time.monotonic()-start),flush=True)
    assert pins()==source
    stats={k:dict(n=len(vs),win=sum(z['won']for z in vs),actions=sum(len(z['steps'])for z in vs),
                 empty=sum(not z['plan']for z in vs),cap=sum(len(z['plan'])>CAP for z in vs))
           for k in sorted(set(t for t,v in keys))for vs in [[z for z in rows if z['task']==k]]}
    info=dict(job=job,which=which,keys=hx(keys),sources=source,stats=stats,sha=sha(traces))
    if check:
        assert info==orig
        freeze(path/'checked.json',dict(info,receipt=sha(path/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(path/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='split':
        z,f=split();print({k:len(v)for k,v in z.items()},collections.Counter(f.values()),len(panel('screen')))
    elif sys.argv[1]=='run':run(sys.argv[2],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
