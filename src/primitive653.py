"""Roll out a primitive policy with no worked examples, using only current public game commands."""
import sqlite3,sys,os,types,time,contextlib
import cold648 as train
import direct609 as runner
from cold648 import ROOT,Path,hx,sha,put,load,panel,t,NS,lang,lib,data,cur
from direct609 import gen,measurements,constrained
OUT=ROOT/'results/program/653'
def options(m,source,decoder):
    assert source.isdigit()and decoder in ('menu','open')
    a=train.config(m,'D')
    a.release=6;a.source=source;a.decoder=decoder
    return a
def pin(a):
    sig=train.pins(a)
    for p in (Path(__file__),Path(runner.__file__),Path(gen.__file__),Path(lang.core.__file__),Path(lib.wording.__file__),
              Path(lang.__file__),Path(panel.validation.__file__),Path(cur.src.frame.__file__),Path(lib.wording.home.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['play653',a.m,a.source,a.decoder,j]))
def dest(a):return OUT/a.m/a.source/a.decoder
def roster():
    # The simulator alone needs these paths. The model receives only public text and command menus.
    p=cur.src.frame.FILE
    assert load(cur.LOCK)['pins'][str(p.resolve().relative_to(ROOT))]==sha(p)
    keys=load(p)['groups']['home']['probe']
    questions=train.release('questions')
    assert len(questions)==120 and [x['case']for x in questions]==list(map(hx,keys))
    return keys,questions
@contextlib.contextmanager
def games(keys,questions):
    names={k:x['q']for k,x in zip(keys,questions)}
    assert len(names)==len(keys)
    with lib.wording.native(names)as workers:
        yield lang.Session('home',workers,names)
def ask(tr,d,q,x,past,mem):
    assert d=='home'and mem is None
    return train.direct(q,x['obs'],x['menu'],past),[]
def legal(d,q,x,past,c):
    assert d=='home'
    return c in x['menu']
def batch(*args):
    b=lang.core.batch
    return types.FunctionType(b.__code__,dict(b.__globals__,ask=ask,legal=legal),b.__name__,b.__defaults__,b.__closure__)(*args)
def origin(a,job):
    d=folder(a,job);doc=load(d/'sealed.json')
    assert doc['job']==job and load(d/'args.json')==vars(a) and doc['pins']==pin(a)
    assert sha(d/'source.tar.gz')==doc['archive']and sha(d/'environment.json')==doc['env']and sha(d/'paths.json')==doc['paths']
    x=load(d/'environment.json')
    assert x['model']==load(ROOT/'env'/(a.m+'.json')) and x['seed']==a.seed and x['rank']==a.rank and x['target']=='full'
    return d,doc
def certified(a):
    p=dest(a)/'checked.json';z=load(p)
    d,doc=origin(a,z['job'])
    assert doc['weights']==train.approved(train.config(a.m,a.v),a.source)[1][a.release]['weights']
    assert z['seal']==sha(d/'sealed.json') and z['metrics']==sha(dest(a)/'metrics.json')
    return load(dest(a)/'metrics.json'),sha(p)
def run(mode,*args):
    assert mode in ('play','grade')
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='grade':original,*args=args
    else:original=job
    a=options(*args);sig=pin(a)
    d=folder(a,original);f,stats,record=train.approved(train.config(a.m,a.v),a.source)
    model=train.path(f,a.release);assert stats[a.release]['weights']==sha(model)
    keys,questions=roster()
    if mode=='play':
        import torch
        from schoollm import loadweights
        d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);loadweights(r,model);r.net.eval()
        tr=r.tok;call=constrained(r)if a.decoder=='menu'else lang.core.modelcall(r)
    else:
        d,doc=origin(a,original);saved=load(d/'paths.json')
        assert doc['source']==record and doc['weights']==sha(model)
        tr=panel.FixedSize(t.tokenizer(a.m))
    rows=[]
    with games(keys,questions)as env:
        for lo,block in lang.core.slices(keys,'home'):
            if mode=='grade':call=panel.validation.recorded(tr,saved[lo:lo+len(block)])
            result=batch(env,block,'P',[],None,tr,call)
            for x,b in zip(result,questions[lo:lo+len(block)]):
                assert x['case']==b['case']and x['first']==b['reset']and x['mission']==hx(b['q'])
                assert 1<=len(x['path'])<=50 and x['win']==int(x['end'])
                for y in x['path']:
                    assert y['reader'] and not y['examples']and y['rule']is None
                    if a.decoder=='menu':
                        assert y['legal']and y['cmd']==gen.decoded(tr,y['reader'])and y['reader']['seq'][-1]==tr.eos_token_id
            rows.extend(result)
            print(mode,a.v,len(rows),round(time.monotonic()-start,1),flush=True)
    assert list(map(hx,keys))==[x['case']for x in rows]and sig==pin(a)
    if mode=='play':
        print('sealed',put(d/'sealed.json',dict(job=job,pins=sig,archive=archive,env=sha(d/'environment.json'),
              source=record,weights=sha(model),paths=put(d/'paths.json',rows),seconds=time.monotonic()-start)))
    else:
        tr.check();assert rows==saved
        loc=dest(a);loc.mkdir(parents=True,exist_ok=False)
        print('verified',put(loc/'checked.json',dict(job=original,validator=job,seal=sha(d/'sealed.json'),
              metrics=put(loc/'metrics.json',measurements(rows)),seconds=time.monotonic()-start)))
        assert certified(a)[0]==measurements(rows)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
