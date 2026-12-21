"""Score an executable, state-dependent episodic memory. Delegate simulation and all sealing to 536."""
import sqlite3,sys,os,functools
import read536 as base
import case543 as memory
from read536 import core,validation as check,ROOT,Path,hx,sha
DOC=ROOT/'notes/544_pre.md'
original_options=core.options
original_describe=core.describe
original_compiler=core.compiler
original_batch=core.batch
original_measure=check.measure
def files(m):return [Path(__file__),DOC,ROOT/'src/case543.py',memory.NOTE,*base.files(m)]
def options(d,m,v,draw,trained,modes):
    assert modes and set(modes)<=set('SDEY') and len(set(modes))==len(modes)
    normal=original_options(d,m,v,draw,trained,('TXPH'if d=='shop'else'TPH')if m=='fixed'else'H')
    normal.modes=modes
    return normal
@functools.lru_cache(maxsize=3)
def recall(d):
    rows,_=core.archive(d)
    return memory.Memory(d,rows)
def first(d,q,x,past):
    return (*original_describe(d,q,x,past),(q,x['obs'],past))
def attend(mem,q,obs,past,desc,mode):
    y=mem.retrieve(q,obs,past,desc,'raw'if mode=='Y'else'both')
    trigger=y['conf']>=.8 and y['support']>=3
    if trigger:assert y['action']is not None
    control=mem.retrieve(q,obs,past,desc,'independent')if mode=='D'and trigger else None
    go=(control or y)['action']if trigger else None
    return go,dict(vote=y,control=control,trigger=trigger,applied=go is not None)
def batch(env,keys,mode,program,mem,tr,call):
    d=env.d
    mem=recall(d)
    online={}
    def propose(rules,desc):
        simple=desc[:3];q,obs,past=desc[3]
        if mode!='E':
            choice=original_compiler.propose(rules,simple)
            if choice is not None:return choice
        action,note=attend(mem,q,obs,past,simple,mode)
        assert id(past)not in online
        online[id(past)]=note
        if action is not None:
            assert len(rules)<100 and action in simple[-1]
            return dict(action=action,index=100)
    def collect(i,q,past,x,c,y,rec):
        hit=rec['rule']
        note=online.pop(id(past),None)
        assert (note is None)==(hit is not None and hit!=100)
        if note is not None:
            assert note['applied']==(hit==100)
            rec['memory543']=note
    core.compiler=core.NS(propose=propose,describe=original_compiler.describe,menus=original_compiler.menus)
    try:
        result=original_batch(env,keys,'H',program,None,tr,call,collect)
        assert not online
        return result
    finally:
        core.compiler=original_compiler
def measure(d,k,x,mode,membership):
    base_row=original_measure(d,k,x,'H',membership)
    base_row['mode']=mode
    z=x['path'];queries=[p['memory543']for p in z if 'memory543'in p]
    fired=sum(p['rule']==100 for p in z)
    direct=base_row['automated']-fired
    assert len(queries)+direct==len(z)and (mode!='E'or direct==0)
    assert fired==sum(v['applied']for v in queries)
    triggers=sum(v['trigger']for v in queries)
    control=sum(v['control']is not None for v in queries)
    assert control==(triggers if mode=='D'else 0)
    return dict(**base_row,rule_commands=direct,case_commands=fired,case_triggers=triggers,
                case_queries=len(queries),case_reads=memory.K*(len(queries)+control))
def setup():
    base.prepare()
    core.files=check.files=files
    core.options=check.options=options
    core.describe=first
    core.batch=check.batch=batch
    check.measure=measure
def entry(op,*args):
    setup()
    assert op in ('read','grade','paired')
    d=args[int(op=='grade')]
    base.test(d)
    if op=='grade':check.run(*args)
    elif op=='read':core.run(*args)
    elif op=='paired':
        assert args[1]=='fixed'
        core.run(*args)
        check.run(os.environ['SLURM_JOB_ID'],*args)
if __name__=='__main__':
    os.umask(0o077);entry(*sys.argv[1:])
