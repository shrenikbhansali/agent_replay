"""Rerun closed policies in the same training rooms, changing only the public assignment."""
import sqlite3,sys,os,functools,contextlib,types
import wording590 as wording
import field568 as field
from wording590 import lessons,ROOT,Path,hx,sha,put,load,policy
from field568 import deploy,own,src,t,up
from own560 import panel,core
DOC=ROOT/'notes/591_pre.md'
OUT=ROOT/'results/program/591'
def config(m,kind,v,job,mode,language):
    assert kind in ('base','warm','demo','own','rule') and language in ('T','0','1','2')
    assert v in ('-','U','G','E','N','K','M')and(v=='-')==(kind in('rule','base','warm'))
    assert (job=='0')==(kind in ('rule','base'))and(m=='fixed')==(kind=='rule')
    assert mode in ('P','D','T')and(mode=='T')==(kind=='rule')
    if v in ('M','K'):assert kind=='own'
    if kind=='base':assert mode=='P'
    if kind=='own':a=field.config('own',m,'1','I',v,job,v,job,mode,'666')
    else:a=panel.config(m,'1','I',v,job,v,job,mode,'000'if v=='-'else'666')
    a.language=language;a.protocol=kind
    return a
def tag(a):return '_'.join(['locale591',a.m,a.protocol,a.w+a.mode,a.language])
def dest(a):return OUT/a.m/a.protocol/(a.w+a.mode)/a.language
def pins(m):
    data=field.pins(m)
    for f in (DOC,Path(__file__),lessons.DOC,Path(lessons.__file__),Path(wording.__file__),lessons.LOCK,wording.LOCK):
        data['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    data['agreement']=wording.pins()
    return data
def preset(a,w,h,m,d,r,validate=False):
    assert d=='home' and w==h==m
    if a.protocol=='base':
        assert a.mode=='P'and not m
        return None,deploy.Route(d,{},[],a.mode,validate),dict(initial=a.m,seed=a.seed)
    if a.protocol=='own':return field.preset(a,w,h,m,d,r,validate)
    return deploy.preset(a,w,h,m,d,r,validate)
class Session(core.Session):
    def start(self,keys):
        xs=super().start(keys)
        assert len(xs)==len(keys)
        for k,(q,x)in zip(keys,xs):
            assert q==self.goals[k]and policy.mission(x['obs'])==q
            assert x['obs'].count(lessons.PREFIX)==1
        return xs
    def step(self,xs,cmds):
        values=super().step(xs,cmds)
        assert all(lessons.PREFIX not in v['obs'] for v in values.values())
        return values
def live_language(language):
    @contextlib.contextmanager
    def live(d,keys):
        cohorts,desc=wording.safe()
        assert d=='home'and list(keys)==cohorts['probe']
        goals={k:lessons.text(desc[hx(k)],language)for k in keys}
        # The simulator is responsible for the game key and the generated task.
        # No template, metadata or reference action is passed to the actor.
        with (policy.pool(3,keys)if language=='T'else wording.native(goals))as workers:
            yield Session(d,workers,goals)
    return live
def module(language):
    obj=field.module()
    obj.config=config;obj.tag=tag;obj.dest=dest;obj.pins=pins;obj.OUT=OUT
    obj.deploy=types.SimpleNamespace(preset=preset,teachers=field.enrollment,verified_batch=deploy.verified_batch)
    obj.src=types.SimpleNamespace(frame=src.frame,live=live_language(language),finished=src.finished)
    obj.sections=lambda a:('home',)
    return obj
def execute(mode,*args):
    if mode=='grade':job,*args=args
    a=config(*args)
    own.prepare()
    obj=module(a.language)
    if mode=='play':obj.run(*args)
    elif mode=='grade':obj.grade(job,*args)
    else:raise ValueError(mode)
if __name__=='__main__':
    os.umask(0o077);execute(*sys.argv[1:])
