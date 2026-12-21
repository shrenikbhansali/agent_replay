"""Repeat the earlier native protocol with updates chosen before the query."""
import sqlite3,sys,os,time,types
import play626 as evaluator
import spend631 as fit
from play626 import ROOT,Path,hx,sha,put,load,panel,gen,t,lang,measurements
OUT=ROOT/'results/program/632'
def options(m,base,k,source,v,decoder='menu'):
    a=fit.config(m,base,k)
    assert source.isdigit()and v in [p+str(n)for p in fit.CHOICES for n in fit.STEPS]and decoder in ('menu','open')
    a.v=v;a.source=source;a.decoder=decoder
    return a
def pin(a):
    q=evaluator.pin(a);q['files'].update(fit.pins(a)['files'])
    for p in (Path(__file__),Path(evaluator.__file__),Path(fit.__file__)):
        q['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return q
def folder(a,j):return ROOT/'runs'/('_'.join(['play632',a.m,a.source,a.v,a.decoder,j]))
def dest(a):return OUT/a.m/a.source/a.v/a.decoder
def source(a):
    d,fees,token=fit.access(fit.config(a.m,a.base,a.k),a.source)
    path=fit.path(d,a.v)
    assert fees[a.v]['weights']==sha(path)
    return path,token
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and load(d/'args.json')==vars(a)and z['pins']==pin(a)
    assert z['env']==sha(d/'environment.json')and z['paths']==sha(d/'paths.json')and z['archive']==sha(d/'source.tar.gz')
    x=load(d/'environment.json')
    assert x['model']==load(ROOT/'env'/(a.m+'.json'))and x['seed']==a.seed and x['rank']==a.rank and x['target']=='full'
    path,token=source(a)
    assert z['source']==token and z['weights']==sha(path)
    return d,z
def certified(a):
    p=dest(a)/'checked.json';z=load(p);d,doc=origin(a,z['job'])
    assert z['seal']==sha(d/'sealed.json')and z['metrics']==sha(dest(a)/'metrics.json')
    return load(dest(a)/'metrics.json'),sha(p)
def run(mode,*args):
    assert mode in ('play','grade')
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='grade':original,*args=args
    else:original=job
    a=options(*args);sig=pin(a)
    d=folder(a,original);model,record=source(a)
    keys,questions=evaluator.roster()
    if mode=='play':
        import torch
        from schoollm import loadweights
        d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);loadweights(r,model);r.net.eval()
        tr=r.tok;call=evaluator.constrained(r)if a.decoder=='menu'else lang.core.modelcall(r)
    else:
        d,doc=origin(a,original);saved=load(d/'paths.json')
        tr=panel.FixedSize(t.tokenizer(a.m))
    rows=[]
    with evaluator.games(keys,questions)as env:
        for lo,block in lang.core.slices(keys,'home'):
            if mode=='grade':call=panel.validation.recorded(tr,saved[lo:lo+len(block)])
            result=evaluator.batch(env,block,'P',[],None,tr,call)
            for x,b in zip(result,questions[lo:lo+len(block)]):
                assert x['case']==b['case']and x['first']==b['reset']and x['mission']==hx(b['q'])
                assert 1<=len(x['path'])<=50 and x['win']==int(x['end'])
                for y in x['path']:
                    assert y['reader']and not y['examples']and y['rule']is None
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
