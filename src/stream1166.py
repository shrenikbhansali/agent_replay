"""A new 120-scenario development stream, preserving a disjoint set of rooms for later."""
import sqlite3,sys,os,json,collections
from pathlib import Path
import guard1157 as g
from guard1157 import s,h,ROOT,put,hx,sha
OUT=ROOT/'results/program/1166'
LOCK=OUT/'allocation.json'
PLAN=ROOT/'notes/1166_pre.md'
PARENTS={'o37':dict(memory='7902089',visible='7902091',mix='7902562',hide='7902625',show='7902627'),
         'phi14':dict(memory='7902206',visible='7902208',mix='7903042',hide='7903044',show='7903046')}
def design():
    p=h.panels()
    scenario=lambda k:str(Path(k).parent.parent)
    old=p['bank']+p['probe']+s.a.sample()
    avoid={scenario(k)for k in old}
    eligible=[k for k in p['development']if scenario(k)not in avoid]
    byroom=collections.defaultdict(list)
    first={}
    for k in sorted(eligible,key=lambda v:hx([1166,'game',v])):
        first.setdefault(scenario(k),k)
    for k in first.values():byroom[h.parts(k)[1]].append(k)
    assert (len(eligible),len(first),len(byroom))==(721,332,56)
    def families(q):return collections.Counter(h.parts(k)[0]for k in q)
    for salt in range(100000):
        selected=[]
        for room in sorted(byroom,key=lambda r:hx([1166,'room',salt,r])):
            selected.extend(byroom[room])
            if len(selected)>=120:break
        if len(selected)!=120:continue
        other=sorted(set(first.values())-set(selected))
        a,b=families(selected),families(other)
        if len(a)==len(b)==6 and min(a.values())>=4 and min(b.values())>=6:break
    else:raise AssertionError('no feasible allocation')
    rooms=lambda q:{h.parts(k)[1]for k in q}
    def describe(q):
        return dict(n=len(q),families=families(q),rooms=len(rooms(q)),prior_rooms=len(rooms(q)&rooms(old)),
                    digest=hx(sorted(map(hx,q))))
    assert not rooms(selected)&rooms(other) and len(other)==212
    selected.sort(key=lambda k:hx([1166,'order',k]))
    return selected,dict(source=sha(Path(__file__)),plan=sha(PLAN),split=sha(h.FILE),salt=salt,
        current=describe(selected),later=describe(other),starts=list(map(hx,selected)),parents=PARENTS)
def run(op,args,job):
    starts,allocation=design()
    assert allocation==json.loads(LOCK.read_text())
    m,arm,view=args;parent=PARENTS[m][arm]
    assert view in ('none','cue')
    path=s.OUT/parent
    verified=json.loads((path/'checked.json').read_text())
    assert verified['args']==[m,'115401',arm,'none','120'] and verified['job']==parent
    assert verified['receipt']==sha(path/'complete.json')
    assert verified['digests']['adapter.safetensors']==sha(path/'adapter.safetensors')
    assert verified['digests']['environment.json']==sha(path/'environment.json')
    assert 'H100' in json.loads((path/'environment.json').read_text())['device']
    pins=g.pins
    def sources(model):
        return dict(pins(model),lock1166=sha(LOCK),parent1166=sha(path/'checked.json'),arm1166=arm)
    # Replace the procedure's probe list only. rooms518.pool independently checks
    # allowed training paths using the original rooms518.panels function.
    original=h.panels
    h.panels=lambda:dict(original(),probe=starts)
    g.pins=sources;g.OUT=OUT
    g.run([m,parent,'free',view,'120'],job,op=='check')
if __name__=='__main__':
    op=sys.argv[1]
    if op=='allocate':
        _,x=design();print(x['current'],x['later'],x['salt']);put(LOCK,x)
    else:
        assert op in ('check','run')
        run(op,sys.argv[3:]if op=='check'else sys.argv[2:],sys.argv[2]if op=='check'else os.environ['SLURM_JOB_ID'])
