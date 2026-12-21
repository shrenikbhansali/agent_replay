"""Roll out deduplicated proposals. Freeze or update the low-level evidence used to locate objects."""
import sqlite3,sys,os,time,itertools,collections
import arrive628 as choose
import play626 as play
import execute602 as sim
from arrive628 import ROOT,Path,hx,sha,put,load,panel,data,lang,lib,cold,cur
OUT=ROOT/'results/program/629'
def config(m,src,decoder,locations):
    a=choose.config(m,src,decoder)
    assert locations in ('fixed','current')
    a.locations=locations
    return a
def classifier(a):return choose.config(a.m,a.src,a.decoder)
def pin(a):
    sig=play.pin(a);sig['files'].update(choose.pins(a)['files'])
    for p in (Path(__file__),Path(sim.__file__),Path(choose.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def dest(a):return OUT/a.m/a.src/a.decoder/a.locations
def evidence(k):
    earlier=sum(choose.earlier(),[])
    bank=lib.remember(earlier+choose.stream(k))
    assert len(bank)==96 and not {x['case']for x in bank}&{x['key']for x in choose.public()}
    return bank
def tests(a):
    msgs,stamp,origin=choose.access(classifier(a))
    _,banks,routes,examples,proof=choose.queries()
    assert stamp==proof
    keys,qs=play.roster()
    where={hx(k):k for k in keys}
    questions={x['case']:x for x in qs}
    assert list(questions)==list(where)
    batches={};actors={};used={};calls={};trials={}
    for arm,indices in routes.items():
        k=int(arm[:3])if a.locations=='current'else 0
        if k not in actors:actors[k]=evidence(k)
        jobs=batches.setdefault(k,{})
        trial=trials[arm]={}
        bank=banks[proof['arms'][arm]['installed']]
        for key,line in indices.items():
            assert key in questions
            p=lib.decode(msgs[line]['text'],bank)
            code=hx([k,key,p])
            job=dict(case=key,form=p)
            assert jobs.setdefault(code,job)==job
            if a.decoder=='syntax':assert p and lib.emit(p)==msgs[line]['text']
            trial[key]=code
            assert calls.setdefault(code,job)==job
        assert len(trial)==120
    refs=dict(asks=origin,plans=hx(calls),route=hx(trials),memory=hx(actors),resets=hx(qs),keys=hx(keys))
    return dict(batch=batches,where=where,questions=questions,actors=actors,calls=calls,trials=trials,msgs=msgs,
                 routes=routes,examples=examples,keys=keys,qs=qs),refs
def checked(a):
    d=dest(a);q=d/'checked.json';u=load(q);p=d/u['origin']
    z=load(p/'sealed.json')
    assert u['seal']==sha(p/'sealed.json')and z['job']==u['origin']and z['pins']==pin(a)
    assert sha(p/'paths.json')==z['paths']and z['args']==vars(a)
    bundle,refs=tests(a)
    assert z['refs']==refs
    return bundle,load(p/'paths.json'),sha(q)
def run(mode,*args):
    assert mode in ('play','verify')
    tic=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);sig=pin(a)
    info,refs=tests(a)
    loc=dest(a);d=loc/j
    if mode=='verify':
        z=load(d/'sealed.json')
        assert z['job']==j and z['args']==vars(a)and z['pins']==sig and z['refs']==refs
        assert sha(d/'paths.json')==z['paths'];prior=load(d/'paths.json')
    paths={};count=len(info['calls'])
    print(mode,'distinct',count,'of',len(info['keys'])*len(info['routes']),flush=True)
    with play.games(info['keys'],info['qs'])as env:
        for k,jobs in info['batch'].items():
            locator=lib.Locator('memory',info['actors'][k])
            for offset,block in lang.core.slices(list(jobs),'home'):
                keys=[info['where'][jobs[x]['case']]for x in block]
                init=env.start(keys)
                for key,(q,s)in zip(keys,init):
                    goal=info['questions'][hx(key)]
                    assert q==goal['q']and hx(s)==goal['reset']and goal['menu']==s['menu']
                forms=[jobs[x]['form']for x in block]
                if mode=='play':rows=lib.execute(env,keys,init,forms,locator)
                else:rows=sim.verify(env,keys,init,forms,locator,[prior[x]for x in block])
                env.finish()
                for x,row in zip(block,rows):
                    assert x not in paths and jobs[x]['case']==row['case']and row['steps']<=50
                    paths[x]=row
                if offset%120==0 or offset+len(block)==len(jobs):
                    print(mode,k,len(paths),count,round(time.monotonic()-tic,1),flush=True)
    assert set(paths)==set(info['calls'])and sig==pin(a)
    if mode=='play':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,refs=refs,args=vars(a),paths=put(d/'paths.json',paths),
             count=len(paths),seconds=time.monotonic()-tic)))
    else:
        assert paths==prior
        print('verified',put(loc/'checked.json',dict(job=job,origin=j,seal=sha(d/'sealed.json'),unique=len(paths),
              steps=sum(r['steps']for r in paths.values()),seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
